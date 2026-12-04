KBS revision KNOSYS-D-26-22778
Five-fold evaluation and waveform scoring

The two-page protocol is in docs/Evaluation_Workflow.pdf. This package
contains the reported settings, radar-only evaluation entry points, and a
separate ECG scorer. The original raw radar processing and trained model
functions are external inputs. The MATLAB radar functions in this package
implement the documented steps starting with prepared heart motion data.

1. Check the five-fold setup

config/fold_protocol.json and matlab/kbs_fold_spec.m record the exact outer
split in Table 4. Each fold trains on 28 participants and holds out seven.
Apply quality screening using the shared screening detector. Derive the lag
and polarity from outer-training radar and ECG pairs. Select the condition
detector on outer-training radar. After the original ECG detrending, scale
each training ECG segment by its maximum absolute value.

Use trained checkpoints to compare DDIM step counts on inner-validation
data within the outer-training set. The rule in Section S7 chooses the
smallest of 10, 20, 30 and 50 steps within 0.001 PCC of the best validation
score. The reported run used 30 steps, training seed 1101, inference seed
3103 and the epoch-500 checkpoints. The JSON records the reported choices.
Use the original run records to identify the inner split unit and IDs,
the checkpoint used for DDIM tuning, and whether the final checkpoint
came from that run or a separate training run. The checker below reads
the inner-validation records from a separate JSON export. For Python
inference, supply the fold checkpoint on the command line.

Check the original records with the optional provenance checker:

  python python/check_kbs_ddim_provenance.py original_ddim_records.json

The JSON input has a selection_pcc list in the candidate order given
in config/fold_protocol.json and a folds list containing one entry per
fold. Each entry contains:

  fold                 F1 through F5
  split_unit           participant or window, as used in that run
  inner_training       the recorded inner-training split
  inner_validation     the recorded inner-validation split
  tuning_checkpoint    the checkpoint used to compare DDIM step counts
  final_checkpoint     the checkpoint used for outer held-out inference

For a participant split, supply lists of participant IDs. For a window
split, supply lists of objects with participant_id, recording_id and
window_id. For each checkpoint supply the original run_id, checkpoint_id
and integer epoch. Compare run and checkpoint IDs within each fold.

The checker validates that the two inner splits are disjoint at the
recorded split unit and belong to the outer-training partition. It applies
the reported PCC rule and checks that the final checkpoint is from epoch
500. It reports whether the recorded final checkpoint is the tuning
checkpoint, a different checkpoint of the same run, or from a separate
training run. The run and split identifiers come from the original
records. This utility checks the supplied records for consistency.

check_kbs_fold_provenance.m checks the actual participant IDs used for lag
estimation (LagPairs), radar detector selection (ConditionDetectorRadar),
ECG targets (TrainingTargets) and DDIM tuning (InnerValidation). Recover
those IDs from the original records or reproduce them with the original
selection code. check_kbs_inner_validation.m checks their training-set
membership and can apply the reported step-selection rule to supplied PCCs.

2. Generate and save all five predictions from radar

From the extracted root, add the MATLAB directory.

  addpath(fullfile(pwd, 'matlab'));

Use build_kbs_frozen_configs.m to build the five frozen MAT files from
original records ordered F1 to F5.
Each record contains Frozen and SourceParticipantIDs. The second structure
uses the four roles in Section 1. Frozen contains Fold, TrainingParticipantID,
InnerValidationParticipantID, LagSamples, Polarity, ConditionDetector,
CheckpointFile, DDIMSteps, Eta and InferenceSeed. The detector fields are
MinPeakDistanceSamples, MinProminence, MinRRSec and MaxRRSec.

  frozenFiles = build_kbs_frozen_configs(originalFoldRecords, settingsDir);

The prepared-radar path takes a manifest with ParticipantID, RecordingID and
RadarFile. Each RadarFile contains a scalar RadarOnly structure with a
normalized continuous CardiacWaveform, original pre-VMD PhaseDifference in
radians, SampleRate of 200 Hz and one-based WindowStartSamples. Use the
original postprocessing outputs with enough margin for the positive lag.
The loader accepts these fields only.

kbs_screen_prepared_radar.m applies the reported cutoffs to each 2048-point
window. kbs_detect_radar_events.m uses the fixed or fold-specific detector
as appropriate. The MATLAB path uses findpeaks and prctile. It uses sample SD, unscaled MAD,
CV on all candidate intervals and the earliest longest admissible interval
run. It rejects a screening window if that run has fewer than three events.
The conditioner uses half-open midpoint boundaries, machine epsilon in
amplitude scaling and clipped mean-RR continuation at the edges. It expects
at least two events in each accepted segment. Check those implementation
choices against the original source before comparing study results.

make_kbs_reference_pipeline.m applies the frozen shift and polarity on the
continuous radar without padding or wrap. It cuts two 1024-point segments
per accepted window and forms the adjusted radar waveform, phase, event
mask, mean RR and heart-rate channels. make_kbs_manuscript_pipeline.m
connects these steps to the original model callbacks. Use
run_kbs_heldout_folds.m to process all five folds.

  pipeline = make_kbs_manuscript_pipeline(@originalLoadCheckpoint, @originalInference);
  [paths, audits] = run_kbs_heldout_folds(radarManifests, frozenFiles, predictionDir, pipeline);

The model handles accept (CheckpointFile, Frozen, spec) for loading, then
(model, conditions, Frozen, spec) for prediction. The same fold runner can
accept the four original callbacks via pipeline.PreprocessAndScreenRadar,
pipeline.ApplyContinuousCalibration, pipeline.BuildRadarConditions and
pipeline.PredictECG. run_radar_only_inference.m is the single-fold entry.
Supply the original callback code for independent review of its file access.

For PyTorch inference on prepared conditions, run the following as one line.

  python python/infer_kbs_radar_only.py --config config/fold_protocol.json --fold F1 --radar-conditions F1_radar_conditions.npz --checkpoint "path/to/F1_checkpoint.pt" --model-factory actual_project.factory:build_model --output F1_radar_predictions.mat

Run it for all five folds. Use a PyTorch build with weights_only support.
The model factory returns the original model with forward_coarse and
predict_noise methods. Pass the original checkpoint for the selected fold
with --checkpoint. Absolute paths are accepted. Relative paths resolve
from the working directory where the command is run.
The radar NPZ holds conditions (N by 5 by 1024), sample_index (immutable
integers), participant_id and window_id (Unicode), segment_index (1 or 2)
and candidate_windows (integer). The runner uses Gaussian residuals, 100
forward steps and 30 DDIM reverse steps with eta=0. The step rounding and
addition of the sample index to the seed are explicit implementation choices.
Confirm both against the archived implementation for numerical reproduction.

3. Open the held-out ECG and score saved waveforms

If using Python, run import_kbs_radar_predictions.m once per fold to create
the MATLAB scoring inputs. Set paths to the five converted MAT files in
that case. After the five predictions exist, prepare a MAT
file with a References table keyed by Fold, ParticipantID and SegmentID.
SegmentID is WindowID followed by /1 or /2. ECG is a cell column of paired
1024-point waveforms on the same time grid. Use the original time indexing
and ECG preprocessing. This stage performs no new ECG-based alignment.

  [summary, foldScores, participantScores, segmentScores] = ...
      score_saved_ecg_reconstructions(paths, referenceFile, @(ref, fs) ref);

The identity function above assumes fully prepared reference waveforms.
For detrended ECG requiring the final per-segment scale, use the helper
prepare_kbs_ecg_targets.m as
@(ref, fs) prepare_kbs_ecg_targets(ref, fs, @(x) x).

score_saved_ecg_reconstructions.m checks all five prediction files before
opening referenceFile. score_ecg_waveforms.m pairs by fold, participant and
segment, then reports PCC, RMSE, MAE, PRD and SNR. It averages segments
within participant and participants equally within fold, then summarizes
the five fold means and their sample SD.
