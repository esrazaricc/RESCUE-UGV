# RESCUE-VLA integrated V2
Run from WSL using existing ROS Jazzy, rescue_ugv, .venv_flir and local world:
`unzip -o /mnt/c/Users/Esra/Downloads/RESCUE_VLA_BUTUNLESIK_V2.zip -d ~/rescue_vla_butunlesik_v2 && bash ~/rescue_vla_butunlesik_v2/run.sh`

- Previous actual mission: three EXPLORE proposals, zero dispatched movements, NO_SAFE_PROGRESS. Candidate rejection reason was not recorded. Do not claim an identified individual map failure.
- Fix candidate memory: rejected targets no longer entered as visited; only measured terminal pose updates it.
- Rotations use the exact prior V64 map_gate (known-free swept footprint, 1.15 m lethal clearance for costmaps, no unknown/outside/lethal footprint cells); 45-degree bounded rotations; live drift guard. This is a different acceptance rule from V1's all-unknown distance transform, not a general reduction in path thresholds. Translational checks unchanged.
- Each movement decision includes raw map snapshots, detailed gate results and rejection causes. Safety stops are still possible.
- Sahra's supplied files copied for provenance in sahra_reference; not executed. A separate optional evidence branch uses her thermal connected-component depth statistics and pinhole approximation, RGB box overlap and stationary timestamp matching; no change to learned policy input, no movement authorization and no lidar confirmation. Current world uses stereographic lens and lidar z=.12 m; submitted calibration lidar z=.20 m. The branch is diagnostic, not a validated replacement localizer.
- Existing weights and intent/skill policy unchanged, synthetic training baseline, no expert trajectory training, no trained GRU. Existing YOLO weights unchanged; no duplicate inference process added by this patch.
- Previous README, REPLAY_REPORT, TRAIN_REPORT and TEST_RESULTS refer to V1 training and tests. New test results in TEST_RESULTS_V2.txt.
- Live end-to-end execution has not been tested here. The same local Gazebo/ROS dependencies as V1 are required. Output: VLA_BUTUNLESIK_V2_KANIT.zip in Downloads. Simulation only. Stop using Ctrl+C if needed.
