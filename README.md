# Radar-to-ECG evaluation workflow and waveform scoring

This repository provides the evaluation protocol, fold configuration, and MATLAB and Python scripts for radar-only inference and scoring of reconstructed ECG waveforms.

| Resource | Contents |
| --- | --- |
| [Evaluation protocol](docs/Evaluation_Workflow.pdf) | Five-fold evaluation, data separation, and scoring procedure |
| [Fold configuration](config/fold_protocol.json) | Reported participant-level outer folds and evaluation settings |
| [MATLAB scripts](matlab/) | Evaluation, provenance checks, and waveform scoring |
| [Python scripts](python/) | Radar-only inference and DDIM provenance checks |
| [Detailed instructions](README.txt) | Inputs, commands, and verification notes |
| [Download the original archive](Evaluation_Workflow_and_Waveform_Scoring.zip) | The same evaluation package as a single ZIP |

The package does not include raw radar or ECG recordings or trained model checkpoints. Rerunning the reported evaluation requires access to the study inputs, original preprocessing outputs, and appropriate checkpoints as described in the detailed instructions.
