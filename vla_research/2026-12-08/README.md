# RESCUE-UGV | RESCUE-VLA research update (2026-12-08)

Simulation-only research snapshot. This is not an autonomous rescue system validated for deployment. Existing repository files and earlier navigation work remain unchanged.

## Architecture
Turkish task instruction -> learned task intent / task proposal -> YOLO and RGB-D observation features -> guarded Nav2 action execution -> new observation. The integrated policy is trained on synthetic task states, with deterministic safety checks and candidate selection. It is not the separately prepared, untrained temporal GRU policy. Gazebo privileged state is for evaluation, not runtime policy input.

## Verified results (recorded runs)
| Run | Decision count | Completed actions | Result |
|---|---:|---:|---|
| Integrated V1 | 3 | 0 | NO_SAFE_PROGRESS |
| Integrated V2 | 2 | 0 | SAFE_ABORT |
| Integrated V3 | 3 | 2 | SAFE_ABORT (stale global map) |
| Integrated V4 | — | — | 26 offline tests in source package; live run pending |

V3: two odometry-verified 45-degree spin goals; third cancelled; final stationary true. No victim boxes or completed rescue mission. Physical final pose and earlier odometry are not synchronized. Prompt intent softmax score 0.980874 is a single example, not accuracy. V4 adds bounded recovery without extending freshness thresholds; forward path restrictions remain. See `evidence/` and `integrated_v4/README_V4.md`.

Perception: YOLO threshold 0.65 selected on validation, test n=32: 15 TP, 5 FP, 9 TN, 3 FN; precision 0.75, recall 0.8333, region accuracy 0.75. No independent world test; training overlap unknown. Temporal pilot: four finite feature vectors using fresh YOLO inference; 218,048 policy parameters, no expert labels, no trajectories, no trained temporal policy. Sahra's reference localization files are in integrated_v4/sahra_reference; stationary surface estimates are not calibrated model-origin errors and LiDAR support is incomplete. No real robot authorization.

## Contents
- `integrated_v4/`: latest simulation baseline, synthetic policy weights, guarded execution, offline tests and reference localization.
- `temporal_vla/`: GRU architecture, data schema, feature extraction and training entry point (expert episodes required).
- `expert_recorder/`: read-only ROS sensor/episode recorder.
- `data_generation/`: simple and complex semantic RGB-D capture scripts.
- `vision_rgbd/`, `perception_benchmark/`, `mission_proposal/`, `earlier_experiments/`: training and evaluation code.
- `evidence/`: original JSON reports from the available runs.

## Local execution
Requires existing Ubuntu/WSL ROS 2 Jazzy, Gazebo Harmonic, Nav2, `~/rescue_ugv` world/assets and existing ROS starter/watchdog scripts; see component READMEs. External/team `.pt` checkpoints are intentionally excluded from Git; their exact source archive, member and SHA-256 are listed in `LOCAL_WEIGHTS.json`. Restore from original local packages before executing the corresponding modules. Do not redistribute weights without checking permission and applicable license. `policy.npz` is the existing synthetic-state policy checkpoint. The repository snapshot is not a self-contained simulator installation. V4 can be run from its original local archive; no need to use the Git copy for the next test.

Next: expert episodes with aligned RGB/depth/LiDAR/odom, action outcomes, independent scene splits; learn temporal policy and verify actual full task success. No Gemstone inference result yet.
