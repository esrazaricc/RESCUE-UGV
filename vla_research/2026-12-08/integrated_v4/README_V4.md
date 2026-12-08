# V4 — bounded cancellation recovery and motion audit
V3 live evidence: two odometry-verified spin goals succeeded; third cancelled on global map wall age 3.107s, sim age 1.032s. Final stationary true. No victim boxes in three views, zero translation, no completed rescue task. Physical final yaw -1.08867 rad differs from the pre-third-turn odometry -1.58768 rad; timestamps do not match. Do not treat this as a calibrated yaw error.

Run in isolated simulation: `bash ~/rescue_vla_butunlesik_v4/run.sh --headless`. Omit --headless for GUI. Same safety thresholds and trained weights. Headless may reduce GUI rendering load, but sensors still render and no performance improvement is guaranteed.
- Motion-time stale global map still cancels immediately. Only after a terminal action result and verified stationary state, at most three recovery events per mission are allowed. Wait for fresh maps with existing thresholds; acquire fresh sensor observation and select a new action; no blind retry of old goal. Other safety errors retain abort behavior. If recovery or refresh fails, abort.
- Record map arrival intervals for distinct increasing source stamps. Duplicate/stale stamps do not refresh receive age.
- Store initial/final odometry and stamp; post-run evaluation compares relative odometry with SDF initial model pose and final Gazebo physical pose. Evaluation only, not policy input; not synchronized or a calibrated reference. No claim of physical task success.
- Forward path rules are unchanged; the recorded SLAM clearance of 0.496 m is below 0.88 m, so translation can remain blocked. No safe approach is demonstrated. Policy still synthetic-state trained, no learned temporal trajectory policy.
- Tests: pure offline functions and prior tests only. No live ROS/Gazebo validation of recovery.
- Result archive: VLA_BUTUNLESIK_V4_KANIT.zip.
