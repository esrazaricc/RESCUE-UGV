#!/bin/bash
# live_node.py duman testi: Gazebo D2 + kara sensor duzenegi + dugum; bir JSON zarfi okunur.
source /opt/ros/jazzy/setup.bash
export PYTHONPATH=$PYTHONPATH:$HOME/rescue_ugv/v7_kaynak/syspath RESCUE_WORKSPACE=$HOME/rescue_ugv
PY=$HOME/rescue_ugv/.venv_runtime/bin/python
R=$HOME/rescue_ugv/perception_runtime_v8
pkill -f "gz sim -s -r"; pkill -f parameter_bridge; sleep 3
(cd $R/sim_test && exec gz sim -s -r worlds/D2_sevde_dunya2_v5_derived.sdf > logs/gz_node.log 2>&1) &
sleep 25
cd $R/sim_test/tools
cat > /tmp/node_smoke.py <<EOF
import sys, time, subprocess, json
from scenarios import SCENARIOS
from rig3 import Rig, set_pose, RIG
w = SCENARIOS["D2"]["world"]
rig = Rig(w, "/tmp")
set_pose(w, RIG, 0, 0, 0.5, 0, 0, 0)
json.dump({"world_from_map": {"xy_m": [0, 0], "yaw_deg": 0}, "registration_validated": False, "source": "smoke"}, open("/tmp/reg.json", "w"))
p = subprocess.Popen(["$PY", "$R/live_node.py", "--ros-args", "-p", "registration_json:=/tmp/reg.json", "-p", "use_aerial:=false"],
                     cwd="$R", stdout=open("/tmp/node.log", "w"), stderr=subprocess.STDOUT)
t0 = time.time()
while time.time() - t0 < 14:
    rig.rclpy.spin_once(rig.node, timeout_sec=0.1)
out = subprocess.run("timeout 8 ros2 topic echo --once /rescue/perception_v8 std_msgs/msg/String", shell=True, capture_output=True, text=True).stdout
print("ECHO:", out[:900])
p.terminate()
EOF
PYTHONPATH=$PYTHONPATH:$R/sim_test/tools $PY /tmp/node_smoke.py
tail -4 /tmp/node.log
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge
