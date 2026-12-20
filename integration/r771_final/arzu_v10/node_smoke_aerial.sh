#!/bin/bash
# live_node.py HAVA + KARA duman testi (Gazebo W1): kara ve hava sensor duzenegi + dugum; zarflar toplanir ve ozetlenir.
# Hava TF'i static_transform_publisher ile verilir (gercek sistemde Sahra/Esra TF'i). GT yalniz ozet kontrolunde.
source /opt/ros/jazzy/setup.bash
export PYTHONPATH=$PYTHONPATH:$HOME/rescue_ugv/v7_kaynak/syspath RESCUE_WORKSPACE=$HOME/rescue_ugv
PY=$HOME/rescue_ugv/.venv_runtime/bin/python
R=$HOME/rescue_ugv/perception_runtime_v8
pkill -f "gz sim -s -r"; pkill -f parameter_bridge; sleep 3
(cd $R/sim_test && exec gz sim -s -r worlds/W1_rescue_disaster_world_v6_derived.sdf > logs/gz_node2.log 2>&1) &
sleep 25
cd $R/sim_test/tools
cat > /tmp/node_smoke2.py <<EOF
import json, math, subprocess, sys, time
sys.path.insert(0, "$R"); sys.path.insert(0, "$R/sim_test/tools")
import live_runner_v8 as lr
from rig3 import set_pose, RIG
sim = lr.Scene("W1")
ex = lr.build_experiment("E1_takip", sim.layout, "on")
gts = sim.place(ex, "on")
live = lr.Live("W1", "/tmp/nodeout")
ar = live.ar
w = live.sc["world"]
ax, ay = ex["aerial_xy"]
set_pose(w, ar.RIG, ax, ay, lr.AERIAL_ALT, 0.0, math.pi / 2, 0.0)
sx, sy, syaw = ex["start"]
set_pose(w, RIG, sx, sy, 0.5, 0, 0, syaw)
json.dump({"world_from_map": {"xy_m": [0, 0], "yaw_deg": 0}, "registration_validated": False, "source": "smoke_identity"}, open("/tmp/reg2.json", "w"))
q = ar.Q_DOWN
tfp = subprocess.Popen(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(ax), "--y", str(ay), "--z", str(lr.AERIAL_ALT),
                        "--qx", str(q[0]), "--qy", str(q[1]), "--qz", str(q[2]), "--qw", str(q[3]),
                        "--frame-id", "world", "--child-frame-id", "aerial_recon/sensor_link/aerial_rgb_optical"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
T = ar.TOPICS
p = subprocess.Popen(["$PY", "$R/live_node.py", "--ros-args", "-p", "registration_json:=/tmp/reg2.json",
                      "-p", "aerial_rgb:=" + T["rgb"], "-p", "aerial_thermal:=" + T["thermal"], "-p", "aerial_depth:=" + T["depth"],
                      "-p", "aerial_period_s:=0.5"], cwd="$R", stdout=open("/tmp/node2.log", "w"), stderr=subprocess.STDOUT)
rec = subprocess.Popen(["ros2", "topic", "echo", "--full-length", "--csv", "/rescue/perception_v8", "std_msgs/msg/String"], stdout=open("/tmp/node2_echo.csv", "w"), stderr=subprocess.DEVNULL)
t0 = time.time()
while time.time() - t0 < 30:
    live.rig.rclpy.spin_once(live.rig.node, timeout_sec=0.1)
rec.terminate(); p.terminate(); tfp.terminate(); time.sleep(1)
live.close()
import re
n = {"ground": 0, "aerial": 0, "tick": 0}
best = None
for line in open("/tmp/node2_echo.csv"):
    line = line.strip()
    if line.startswith('"') and line.endswith('"'):
        line = line[1:-1].replace('""', '"')
    try:
        e = json.loads(line)
    except Exception:
        continue
    n[e["source"]] = n.get(e["source"], 0) + 1
    if e["source"] == "aerial" and e["targets"] and any(t["map_xy"] for t in e["targets"]):
        best = e
print("ZARF SAYILARI", n)
print("GT(dunya=map):", [(g["id"], [round(float(v), 2) for v in g["center"][:2]]) for g in gts])
if best:
    print("HAVA ZARFI hedefler:", [(t["target_id"], t["map_xy"], t["tracking_status"], t["sensor_support"]["aerial"]) for t in best["targets"]], best["warnings"], best["world_map"])
else:
    print("HAVA ZARFINDA konumlu hedef YOK")
EOF
PYTHONPATH=$PYTHONPATH:$R:$R/sim_test/tools $PY /tmp/node_smoke2.py 2>&1 | tail -8
tail -3 /tmp/node2.log
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge
