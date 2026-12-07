#!/usr/bin/env bash
set -eo pipefail
cd "$HOME/rescue_ugv"
source /opt/ros/jazzy/setup.bash
ros2 pkg prefix nav2_regulated_pure_pursuit_controller >/dev/null || { echo "RPP paketi eksik"; exit 2; }
if ros2 node list 2>/dev/null | grep -Eq "^/(controller_server|ros_gz_bridge|rescue_safety_watchdog_v2)$"; then echo "Mevcut ROS sureci var, tekrar baslatma"; exit 2; fi
mkdir -p test_sonuclari/low_lidar_rpp
WORLD="$PWD/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf"
CLOCK_TOPIC="/world/rescue_disaster_30x30_v4/clock"
if ! gz topic -l | grep -Fxq "$CLOCK_TOPIC"; then CLOCK_TOPIC="/clock"; fi
gz topic -l | grep -Fxq "$CLOCK_TOPIC" || { echo 'Gazebo clock yok'; exit 2; }
nohup ros2 run ros_gz_bridge parameter_bridge \
"${CLOCK_TOPIC}@rosgraph_msgs/msg/Clock[gz.msgs.Clock" \
'/rescue_ugv/camera@sensor_msgs/msg/Image[gz.msgs.Image' \
'/rescue_ugv/depth@sensor_msgs/msg/Image[gz.msgs.Image' \
'/rescue_ugv/thermal@sensor_msgs/msg/Image[gz.msgs.Image' \
'/rescue_ugv/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' \
'/model/rescue_ugv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry' \
'/model/rescue_ugv/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' \
--ros-args -r "${CLOCK_TOPIC}:=/clock" > test_sonuclari/low_lidar_rpp/bridge.log 2>&1 &
sleep 5
export RESCUE_SIM_BACKUP=1
nohup python3 -u scripts/safety_watchdog_v2.py --run > test_sonuclari/low_lidar_rpp/watchdog.log 2>&1 &
nohup ros2 launch "$PWD/rescue_nav2_jazzy_integration/launch/rescue_nav2_low_lidar_rpp.launch.py" > test_sonuclari/low_lidar_rpp/nav2.log 2>&1 &
source .venv_flir/bin/activate
nohup python3 -u rescue_final_integration/thermal_localizer.py --world "$WORLD" > test_sonuclari/low_lidar_rpp/localizer.log 2>&1 &
for SENSOR in camera depth thermal scan; do
  timeout 15s ros2 topic echo "/rescue_ugv/$SENSOR" --once --field header --qos-reliability best_effort || { echo "$SENSOR FAIL"; exit 2; }
  echo "$SENSOR PASS"
done
for NODE in controller_server planner_server collision_monitor velocity_smoother; do
  READY=0
  for i in {1..10}; do
    if timeout 5s ros2 lifecycle get "/$NODE" 2>/dev/null | grep -Fxq 'active [3]'; then READY=1; break; fi
    sleep 2
  done
  [[ "$READY" == 1 ]] || { echo "$NODE FAIL"; exit 2; }
  echo "$NODE active [3]"
done
ros2 param get /controller_server general_goal_checker.xy_goal_tolerance
ros2 param get /planner_server GridBased.tolerance
ros2 topic info /model/rescue_ugv/cmd_vel -v
ros2 param get /controller_server FollowPath.plugin
ros2 param get /controller_server FollowPath.use_collision_detection
ros2 run tf2_ros tf2_echo rescue_ugv/chassis rescue_ugv/chassis/lidar --ros-args -p use_sim_time:=true > test_sonuclari/low_lidar_rpp/lidar_tf.log 2>&1 &
TF_PID=$!
sleep 3
kill -TERM "$TF_PID" 2>/dev/null || true
wait "$TF_PID" 2>/dev/null || true
cat test_sonuclari/low_lidar_rpp/lidar_tf.log
python3 "$HOME/rescue_hareket_duzeltme/check_scan.py"
echo 'ROS HAZIR - tek Watchdog yayincisini kontrol et' 
