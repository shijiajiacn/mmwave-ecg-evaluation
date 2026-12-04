"""Manuscript-based residual DDIM inference on prepared radar conditions."""

import argparse
import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat


CONDITION_CHANNELS = 5
SEGMENT_SAMPLES = 1024


def fold_record(path, fold_id):
    protocol = json.loads(path.read_text(encoding="utf-8"))
    fold = next(row for row in protocol["folds"] if row["fold"] == fold_id)
    runtime = protocol["inference"]
    held_out = set(fold["held_out_participant_ids"])
    training = set(fold["outer_training_participant_ids"])
    if len(held_out) != 7 or len(training) != 28 or training & held_out:
        raise ValueError(f"{fold_id}: invalid outer split.")
    if runtime["eta"] != 0 or runtime["condition_channels"] != CONDITION_CHANNELS:
        raise ValueError("Expected the five-channel deterministic DDIM protocol.")
    if not 2 <= runtime["reverse_steps"] <= runtime["forward_steps"]:
        raise ValueError("The DDIM step count must be within the forward schedule.")
    lower, upper = runtime["linear_beta"]
    if not 0 < lower < upper < 1:
        raise ValueError("Expected increasing diffusion betas between zero and one.")
    return fold, runtime


def read_radar_conditions(path, held_out_ids):
    names = {"conditions", "sample_index", "participant_id", "window_id", "segment_index", "candidate_windows"}
    with np.load(path, allow_pickle=False) as records:
        if set(records.files) != names:
            raise ValueError("The inference NPZ must contain only the documented radar fields.")
        arrays = {name: records[name] for name in names}

    conditions = arrays["conditions"]
    if (conditions.ndim != 3 or conditions.shape[0] == 0
            or conditions.shape[1:] != (CONDITION_CHANNELS, SEGMENT_SAMPLES)
            or conditions.dtype.kind != "f" or not np.isfinite(conditions).all()):
        raise ValueError("Expected finite N-by-5-by-1024 radar conditions.")
    count = conditions.shape[0]
    for name in ("sample_index", "participant_id", "window_id", "segment_index"):
        if arrays[name].shape != (count,):
            raise ValueError(f"Expected one {name} value per radar segment.")
    sample_ids = arrays["sample_index"]
    if sample_ids.dtype.kind not in "iu" or (sample_ids < 0).any() or len(np.unique(sample_ids)) != count:
        raise ValueError("Expected unique, nonnegative immutable integer sample indices.")
    participants = arrays["participant_id"]
    windows = arrays["window_id"]
    if participants.dtype.kind != "U" or set(participants) != set(held_out_ids):
        raise ValueError("Radar manifest participant IDs must match the fold's hold-out group.")
    if windows.dtype.kind != "U" or not all(len(window.strip()) for window in windows):
        raise ValueError("Expected nonempty text window IDs.")
    segments = arrays["segment_index"]
    if segments.dtype.kind not in "iu" or not np.isin(segments, (1, 2)).all():
        raise ValueError("Segment indices must be 1 and 2 within each window.")
    keys = set(zip(participants, windows, segments))
    if len(keys) != count or any((subject, window, 3 - int(seg)) not in keys for subject, window, seg in keys):
        raise ValueError("Every accepted radar window must supply exactly two distinct segments.")
    candidates = arrays["candidate_windows"]
    if candidates.shape != () or candidates.dtype.kind not in "iu" or int(candidates) < count // 2:
        raise ValueError("Expected the original candidate window count, at least as large as the accepted count.")
    return arrays


def load_model(checkpoint_path, fold_id, runtime, factory):
    if "weights_only" not in inspect.signature(torch.load).parameters:
        raise RuntimeError("This entry requires a PyTorch runtime that supports weights_only=True.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint dictionary with archived metadata.")
    state = checkpoint.get("model_state")
    if not isinstance(state, dict):
        raise ValueError("Expected an archived checkpoint with a model_state dictionary.")
    first = state.get("coarse.enc1.0.weight")
    if first is not None and first.shape[1] != CONDITION_CHANNELS:
        raise ValueError("The archived CoarseNet input layer has a different channel count.")
    if checkpoint.get("epoch") != runtime["checkpoint_epoch"]:
        raise ValueError("Expected the original final-epoch checkpoint for this fold.")
    if checkpoint.get("fold", fold_id) != fold_id:
        raise ValueError("The checkpoint fold metadata disagree with the requested fold.")
    cfg = checkpoint.get("cfg", {})
    if cfg.get("seed", runtime["training_seed"]) != runtime["training_seed"]:
        raise ValueError("The checkpoint training seed differs from the primary run.")

    model = factory(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def reconstruct(model, conditions, sample_indices, runtime):
    """Apply Eqs. (31) to (32c). Each sample owns its Gaussian RNG state."""
    coarse = model.forward_coarse(conditions)
    expected = (conditions.shape[0], 1, SEGMENT_SAMPLES)
    if tuple(coarse.shape) != expected:
        raise ValueError("CoarseNet must return B-by-1-by-1024.")
    total = runtime["forward_steps"]
    steps = runtime["reverse_steps"]
    alpha_bar = torch.cumprod(1 - torch.linspace(*runtime["linear_beta"], total, device=coarse.device), dim=0)
    # Spacing and seed combination are explicit choices of this implementation.
    grid = torch.linspace(total, 1, steps, dtype=torch.float64).round().to(torch.int64).tolist()
    noise = []
    for sample_index in sample_indices:
        seed = (runtime["base_seed"] + int(sample_index)) % (1 << 63)
        generator = torch.Generator(device=coarse.device).manual_seed(seed)
        noise.append(torch.randn((1, SEGMENT_SAMPLES), device=coarse.device, generator=generator))
    residual = torch.stack(noise)
    for index, step in enumerate(grid):
        time = torch.full((conditions.shape[0],), step, dtype=torch.long, device=coarse.device)
        estimated_noise = model.predict_noise(residual, conditions, coarse, time)
        if tuple(estimated_noise.shape) != expected:
            raise ValueError("The denoising network must return B-by-1-by-1024.")
        current = alpha_bar[step - 1]
        clean = (residual - (1 - current).sqrt() * estimated_noise) / current.sqrt()
        if index + 1 < len(grid):
            following = alpha_bar[grid[index + 1] - 1]
            residual = following.sqrt() * clean + (1 - following).sqrt() * estimated_noise
    predictions = coarse + clean
    if not torch.isfinite(predictions).all():
        raise ValueError("The reconstructed waveform contains nonfinite samples.")
    return predictions[:, 0, :]


def run(args):
    fold, runtime = fold_record(args.config, args.fold)
    if args.output.suffix.lower() != ".mat" or args.output.exists() or args.batch_size < 1:
        raise ValueError("Use a new .mat output path and a positive batch size.")
    array = read_radar_conditions(args.radar_conditions, fold["held_out_participant_ids"])
    module, function = args.model_factory.rsplit(":", 1)
    factory = getattr(importlib.import_module(module), function)
    checkpoint_path = args.checkpoint.expanduser()
    model = load_model(checkpoint_path, args.fold, runtime, factory).to(args.device, dtype=torch.float32)
    conditions = array["conditions"]
    predictions = []
    for start in range(0, len(conditions), args.batch_size):
        batch = slice(start, start + args.batch_size)
        tensor = torch.as_tensor(conditions[batch], device=args.device, dtype=torch.float32)
        predictions.append(reconstruct(model, tensor, array["sample_index"][batch], runtime).cpu().numpy())

    savemat(args.output, {
        "Fold": args.fold,
        "ParticipantID": array["participant_id"].astype(object).reshape(-1, 1),
        "WindowID": array["window_id"].astype(object).reshape(-1, 1),
        "SegmentIndex": array["segment_index"].reshape(-1, 1),
        "SampleIndex": array["sample_index"].reshape(-1, 1),
        "PredictionECG": np.concatenate(predictions),
        "CandidateWindows": int(array["candidate_windows"]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", choices=["F1", "F2", "F3", "F4", "F5"], required=True)
    parser.add_argument("--radar-conditions", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Original final-epoch checkpoint file for the selected fold")
    parser.add_argument("--model-factory", required=True, help="Original model factory as module:function")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    run(parser.parse_args())
