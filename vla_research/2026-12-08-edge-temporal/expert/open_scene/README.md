# RESCUE automatic expert pilot — model pose correction
Simulation-only, isolated GZ_PARTITION. No ROS or physical motor bridge.
Original failure: initial privileged pose mismatch, zero steps despite five sensor streams.
Robot model pose is now obtained from the Gazebo PosePublisher plugin (model-only Pose_V on /model/rescue_ugv/pose), synchronized with sensor frames. LiDAR-reported pose retained only in initial diagnostics. Missing/stale/ambiguous model pose blocks movement. No tolerance or speed relaxation.
Run: bash run.sh
Output: RESCUE_UZMAN_PILOT_KANIT_*.zip in Windows Downloads.
INITIAL_POSE_DIAGNOSTIC.json records measured model, LiDAR, odometry poses and timestamps when capture succeeds. Teacher-only pose never enters LiDAR NPZ or odometry features. This pilot remains review_required and training_eligible=false; no geometric calibration established.
Seven offline unit tests passed; real Gazebo transport, motion and training not validated in this environment.
