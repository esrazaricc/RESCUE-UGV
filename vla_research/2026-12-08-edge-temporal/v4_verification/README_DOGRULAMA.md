# V4 identity verification correction — simulation research only

V4 ended CANDIDATE_REPORTED after a visually false detection of a wall. This patch keeps the original weights, navigation and watchdog unchanged. RGB and depth repetition alone no longer marks an identity corroborated: a same-box thermal/depth candidate is required for three consecutive compatible observations, with RGB and depth within 20 ms of thermal. This is a conservative corroboration gate, not proof of identity or correct camera calibration. It may reject real victims with absent or weak thermal contrast.

The current stereographic projection has not been calibrated. APPROACH is deliberately blocked; FIND_APPROACH_REPORT cannot finish by reporting an uncalibrated nearby box. Even FIND_REPORT may only produce a candidate, not a verified success; nonzero exit is intentional. No new forward-motion permission is introduced. Do not use this package on a physical robot.

## Offline replay first (no Gazebo needed)
Use existing .venv_flir and original V4 evidence archive:

```
python -m unittest -v test_unified test_integration test_bootstrap test_recovery test_verification
python replay_v4_identity.py ~/Downloads/VLA_BUTUNLESIK_V4_KANIT.zip
```

31 offline unit tests passed, Python compile and bash syntax checks passed. Actual V4 replay: 16 observations, 6 distinct RGB images, 13 YOLO-positive observations, 0 thermal corroborations, original final report blocked. Replayed actions are counterfactual for original observations, not a new closed-loop trajectory. Gazebo/ROS live behavior and positive victim recall were not tested. Live run.sh is included for later simulation diagnostics only; do not expect completed approach until localization and navigation validation are resolved.
