#!/bin/bash
# live_node.py V9 konulari duman testi (Gazebo W1): survey_cmd start -> hava kareleri -> survey_cmd finish ->
# /rescue/perception/aerial_survey + /rescue/perception/r18_candidates; verify_request -> arrival_verification.
# Hava TF'i static_transform_publisher ile (gercek sistemde IHA TF'i). GT yalniz ozet satirinda.
source /opt/ros/jazzy/setup.bash
export PYTHONPATH=$PYTHONPATH:$HOME/rescue_ugv/v7_kaynak/syspath RESCUE_WORKSPACE=$HOME/rescue_ugv
PY=$HOME/rescue_ugv/.venv_runtime/bin/python
R=$(cd "$(dirname "$0")" && pwd)
OUT=$R/reports/node_smoke_v9
mkdir -p $OUT $R/sim_test/logs
pkill -f "gz sim -s -r"; pkill -f parameter_bridge; sleep 3
(cd $R/sim_test && exec gz sim -s -r worlds/W1_rescue_disaster_world_v6_derived.sdf > logs/gz_node_v9.log 2>&1) &
sleep 25
cat > /tmp/node_smoke_v9.py <<EOF
import json, math, subprocess, sys, time
sys.path.insert(0, "$R"); sys.path.insert(0, "$R/sim_test/tools")
import live_runner_v8 as lr
from rig3 import set_pose, RIG
sim = lr.Scene("W1")
ex = lr.build_experiment("E1_takip", sim.layout, "on")
gts = sim.place(ex, "on")
live = lr.Live("W1", "/tmp/nodeout_v9")
ar = live.ar
w = live.sc["world"]
ax, ay = ex["aerial_xy"]
set_pose(w, ar.RIG, ax, ay, lr.AERIAL_ALT, 0.0, math.pi / 2, 0.0)
sx, sy, syaw = ex["start"]
set_pose(w, RIG, sx, sy, 0.5, 0, 0, syaw)
json.dump({"world_from_map": {"xy_m": [0, 0], "yaw_deg": 0}, "registration_validated": True, "p90_nn_error_m": 0.05,
           "source": "smoke_identity"}, open("/tmp/reg_v9.json", "w"))
q = ar.Q_DOWN
tfp = subprocess.Popen(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(ax), "--y", str(ay), "--z", str(lr.AERIAL_ALT),
                        "--qx", str(q[0]), "--qy", str(q[1]), "--qz", str(q[2]), "--qw", str(q[3]),
                        "--frame-id", "world", "--child-frame-id", "aerial_recon/sensor_link/aerial_rgb_optical"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
T = ar.TOPICS
p = subprocess.Popen(["$PY", "$R/live_node.py", "--ros-args", "-p", "registration_json:=/tmp/reg_v9.json",
                      "-p", "aerial_rgb:=" + T["rgb"], "-p", "aerial_thermal:=" + T["thermal"], "-p", "aerial_depth:=" + T["depth"],
                      "-p", "aerial_period_s:=0.5", "-p", "panel_dir:=$OUT/panel", "-p", "use_sim_time:=true"], cwd="$R",
                     stdout=open("$OUT/node.log", "w"), stderr=subprocess.STDOUT)
recs = {}
for name, topic in (("env", "/rescue/perception_v9"), ("survey", "/rescue/perception/aerial_survey"),
                    ("cands", "/rescue/perception/r18_candidates"), ("ver", "/rescue/perception/arrival_verification")):
    recs[name] = subprocess.Popen(["ros2", "topic", "echo", "--full-length", "--csv", topic, "std_msgs/msg/String"],
                                  stdout=open(f"$OUT/{name}.csv", "w"), stderr=subprocess.DEVNULL)
def spin(s):
    t0 = time.time()
    while time.time() - t0 < s:
        live.rig.rclpy.spin_once(live.rig.node, timeout_sec=0.1)
def pub(topic, d):
    subprocess.run(["ros2", "topic", "pub", "--once", topic, "std_msgs/msg/String", "{data: '" + json.dumps(d) + "'}"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
spin(12)
pub("/rescue/perception/survey_cmd", {"cmd": "start", "area_world_xyxy": [ax - 8, ay - 8, ax + 8, ay + 8], "altitude_m": lr.AERIAL_ALT})
spin(8)
# hava duzenegi ikinci noktaya (gercekte IHA rotasi): ayni kisiyi farkli bakistan gormek icin; TF de guncellenir
tfp.terminate(); tfp.wait()
ax2, ay2 = ax + 2.0, ay + 1.0
set_pose(w, ar.RIG, ax2, ay2, lr.AERIAL_ALT, 0.0, math.pi / 2, 0.0)
tfp = subprocess.Popen(["ros2", "run", "tf2_ros", "static_transform_publisher", "--x", str(ax2), "--y", str(ay2), "--z", str(lr.AERIAL_ALT),
                        "--qx", str(q[0]), "--qy", str(q[1]), "--qz", str(q[2]), "--qw", str(q[3]),
                        "--frame-id", "world", "--child-frame-id", "aerial_recon/sensor_link/aerial_rgb_optical"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
spin(8)
pub("/rescue/perception/survey_cmd", {"cmd": "finish", "session_id": "smoke"})
spin(4)
pub("/rescue/perception/verify_request", {"target_id": "V001"})
spin(4)
for r in recs.values():
    r.terminate()
p.terminate(); tfp.terminate(); time.sleep(1)
live.close()
def rows(name):
    out = []
    for line in open(f"$OUT/{name}.csv"):
        line = line.strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1].replace('""', '"')
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out
env, sv, cd, ve = rows("env"), rows("survey"), rows("cands"), rows("ver")
summ = {"envelopes": len(env), "schemas": sorted({e.get("schema") for e in env}),
        "motion_true": sum(int(e.get("motion_authorized") is True) for e in env),
        "survey_msgs": [s.get("status", s.get("schema")) for s in sv],
        "survey_victims": [(v["victim_id"], v["status"], v["map_xy"], v["sigma_h_m"]) for s in sv for v in s.get("victims", [])],
        "coverage": [s.get("coverage", {}).get("covered_fraction") for s in sv],
        "r18_tasks": [t for c in cd for t in c.get("tasks", [])],
        "r18_not_sendable": [(x["victim_id"], x["reasons"]) for c in cd for x in c.get("candidates", []) if not x["sendable"]],
        "verification": [(v.get("target_id"), v.get("status"), v.get("reasons")) for v in ve],
        "panel_result": __import__("os").path.exists("$OUT/panel/result.json"),
        "GT_dunya": [(g["id"], [round(float(v), 2) for v in g["center"][:2]]) for g in gts]}
json.dump(summ, open("$OUT/OZET.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
EOF
PYTHONPATH=$PYTHONPATH:$R:$R/sim_test/tools $PY /tmp/node_smoke_v9.py 2>&1 | tail -40
tail -3 $OUT/node.log
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge
