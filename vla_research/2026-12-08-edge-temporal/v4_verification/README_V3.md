# RESCUE VLA V3 — stationary map refresh and bounded simulation spin evidence

Run only in the isolated Gazebo simulation:
`bash ~/rescue_vla_butunlesik_v3/run.sh`

This is a targeted patch to V2, not a new learned policy. Both trained weight files are byte-identical to V2.
- Recorded V2: two EXPLORE decisions, no motion; 11/427 unknown SLAM cells in rotation disk; global and local gates passed; nearest LiDAR 2.130129 m; next step STALE global.
- Wait at most 15 wall seconds for fresh maps while measured stationary and no dispatched motion goal. Existing freshness limits remain. During motion a stale map still cancels the goal.
- In simulation only, an alternative rotation gate permits sparse unknown SLAM cells (at most 5% of swept disk, outside the inner 0.4 m zone), only when global and local gates pass, no 253 cost inside either sweep, no known non-free SLAM cells inside sweep, SLAM known obstacle clearance >=1.15 m, validated near-center horizontal LiDAR geometry, fresh full circle scan (at least 300 finite returns, min clearance >=1.15 m, no invalid data). +inf is treated as Gazebo no-return, not physical-world safety evidence. No map edited. Rechecked during rotation. This is a changed rotation authorization, not a proof of physical safety.
- Forward path and approach clearance rules, planner unknown policy, collision monitor, watchdog and 45 degree rotation limit are unchanged.
- The raw replay fixture is copied from V2 evidence. Tests supply valid TF and receive freshness as controlled assumptions because those are not recorded in the fixture. Live TF and fresh scan evidence are required at runtime.
- No ROS/Gazebo live execution was performed in the packaging environment. A successful offline gate is not successful robot motion or task completion.
- Result zip: VLA_BUTUNLESIK_V3_KANIT.zip. Check SPIN_PREFLIGHT_PASS, action terminal results, motion evidence, and mission report.
