"""Check recorded inner splits, DDIM selection, and final checkpoint lineage."""

import argparse
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    require(isinstance(value, str) and bool(value.strip()),
            "Identifiers must be nonempty strings.")
    return value


def unique_members(values):
    require(isinstance(values, list) and values, "Each split must be a nonempty list.")
    members = [identifier(value) for value in values]
    require(len(members) == len(set(members)), "Duplicate participant ID in a split.")
    return set(members)


def split_members(unit, values):
    if unit == "participant":
        participants = unique_members(values)
        return participants, participants
    require(unit == "window", "split_unit must be participant or window.")
    require(isinstance(values, list) and values, "Each split must be a nonempty list.")
    keys = [
        tuple(identifier(entry[field])
              for field in ("participant_id", "recording_id", "window_id"))
        for entry in values
    ]
    require(len(keys) == len(set(keys)), "Duplicate radar window in a split.")
    return {key[0] for key in keys}, set(keys)


def checkpoint(record):
    epoch = record["epoch"]
    require(type(epoch) is int and epoch > 0, "Checkpoint epoch must be a positive integer.")
    return identifier(record["run_id"]), identifier(record["checkpoint_id"]), epoch


def check_fold(spec, record, final_epoch):
    allowed = set(spec["outer_training_participant_ids"])
    unit = record["split_unit"]
    train_ids, train_keys = split_members(unit, record["inner_training"])
    validation_ids, validation_keys = split_members(unit, record["inner_validation"])
    require((train_ids | validation_ids) <= allowed,
            "Inner training or validation includes subjects outside the outer-training set.")
    require(train_keys.isdisjoint(validation_keys),
            "Inner training and validation overlap at the recorded split unit.")

    tuning = checkpoint(record["tuning_checkpoint"])
    final = checkpoint(record["final_checkpoint"])
    require(final[2] == final_epoch, f"The reported final checkpoint must be epoch {final_epoch}.")
    if final == tuning:
        lineage = "same_checkpoint"
    elif final[0] == tuning[0]:
        lineage = "same_run_different_checkpoint"
    else:
        lineage = "separate_training_run"

    return {
        "fold": spec["fold"],
        "split_unit": unit,
        "inner_training_count": len(train_keys),
        "inner_validation_count": len(validation_keys),
        "inner_validation_participant_count": len(validation_ids),
        "tuning_checkpoint": record["tuning_checkpoint"],
        "final_checkpoint": record["final_checkpoint"],
        "checkpoint_lineage": lineage,
    }


def select_steps(scores, rule, reported_steps):
    steps = rule["candidate_steps"]
    require(isinstance(scores, list) and len(scores) == len(steps)
            and all(type(x) in (int, float) and math.isfinite(x) and -1 <= x <= 1
                    for x in scores), "Give one valid PCC per candidate, in config order.")
    best_pcc = max(scores)
    selected = min(k for k, pcc in zip(steps, scores)
                   if best_pcc - pcc <= rule["pcc_tolerance"] + 1e-12)
    require(selected == reported_steps, f"The supplied scores select {selected}, not {reported_steps}.")
    return selected


def check_protocol(config, records):
    rule = config["ddim_step_selection"]
    inference = config["inference"]
    selected = select_steps(records["selection_pcc"], rule, inference["reverse_steps"])
    fold_records = records["folds"]
    by_fold = {fold["fold"]: fold for fold in fold_records}
    require(len(fold_records) == len(by_fold)
            and set(by_fold) == {fold["fold"] for fold in config["folds"]},
            "Supply exactly one original record for each of the five outer folds.")
    summaries = []
    for spec in config["folds"]:
        try:
            summaries.append(check_fold(spec, by_fold[spec["fold"]], inference["checkpoint_epoch"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{spec['fold']}: {exc}") from exc
    return {
        "selected_ddim_steps": selected,
        "folds": summaries,
        "scope": "Consistency check of submitted records against the reported protocol.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSON exported from the original run records.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "config" / "fold_protocol.json")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        records = json.loads(args.records.read_text(encoding="utf-8-sig"))
        report = check_protocol(config, records)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
