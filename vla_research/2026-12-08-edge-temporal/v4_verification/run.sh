#!/usr/bin/env bash
# Starts only a dedicated simulation session; no packages downloaded, no ROS configs modified.
set -eo pipefail
BASE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HOME/rescue_ugv"
D="${RESCUE_DOWNLOADS:-$HOME/Downloads}"; [[ -d "$D" ]] || D="$HOME"
OUT="$HOME/rescue_vla_unified_runs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT"
exec 9>"$HOME/.rescue_vla_unified.lock"
flock -n 9 || { echo 'RESCUE VLA zaten çalışıyor.'; exit 2; }
PIDS=(); MISSION_PID=''; RC=2
archive(){ python3 - "$OUT" "$D" <<'PY'
import sys,zipfile
from pathlib import Path
p,d=map(Path,sys.argv[1:]);dest=d/'VLA_BUTUNLESIK_V4_DOGRULAMA_KANIT.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f in p.rglob('*'):
  if f.is_file():z.write(f,f.relative_to(p))
print('SONUC ZIP:',dest)
PY
}
cleanup(){
  trap - INT TERM EXIT
  if [[ -n "$MISSION_PID" ]] && kill -0 "$MISSION_PID" 2>/dev/null; then
    kill -INT "$MISSION_PID" 2>/dev/null || true
    for i in $(seq 1 30); do kill -0 "$MISSION_PID" 2>/dev/null || break; sleep 1; done
    kill -TERM "$MISSION_PID" 2>/dev/null || true
  fi
  # Stop only process groups launched by this invocation; Gazebo is also stopped on failure.
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done
  sleep 1
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null || true; done
  archive || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
exec > >(tee -a "$OUT/launcher.log") 2>&1
[[ -f /opt/ros/jazzy/setup.bash && -f "$ROOT/.venv_flir/bin/activate" ]] || { echo 'ROS Jazzy veya .venv_flir bulunamadı'; exit 2; }
cd "$ROOT"
source /opt/ros/jazzy/setup.bash
source .venv_flir/bin/activate
WORLD="$ROOT/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf"
START="$HOME/rescue_fizik_normal/start_ros.sh"
[[ -f "$START" ]] || START="$ROOT/rescue_fizik_normal/start_ros.sh"
BRIDGE="$ROOT/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py"
for f in "$WORLD" "$START" "$BRIDGE" "$BASE/arzu_best.pt" "$BASE/policy.npz"; do [[ -f "$f" ]] || { echo "Gerekli dosya yok: $f"; exit 2; }; done
python - "$WORLD" <<'PY'
import sys,xml.etree.ElementTree as E, pathlib
p=pathlib.Path(sys.argv[1]);r=E.parse(p);w=r.find('world');assert w is not None and w.attrib['name']=='rescue_disaster_30x30_v4'
m=w.find("model[@name='rescue_ugv']/link[@name='chassis']");assert m is not None
for name in ('front_camera','victim_depth_camera'):
 s=m.find(f"sensor[@name='{name}']");assert s is not None
 assert list(map(float,s.findtext('pose').split()))==[.36,0,.12,0,0,0]
 assert abs(float(s.findtext('camera/horizontal_fov'))-1.3962634)<1e-5
 assert int(s.findtext('camera/image/width'))==320 and int(s.findtext('camera/image/height'))==240
 assert s.findtext('camera/lens/type')=='stereographic'
missing=[]
for u in r.iter('uri'):
 t=(u.text or '').strip()
 if t.startswith('../') and not (p.parent/t).exists():missing.append(t)
if missing:raise SystemExit('Yerel mesh eksik: '+str(missing[:10]))
import rclpy,torch,ultralytics,cv2
print('DEPENDENCIES_OK',torch.__version__, 'CUDA',torch.cuda.is_available())
PY
(cd "$BASE" && python -m unittest -q test_unified test_integration test_bootstrap test_recovery test_verification)
echo "ccb75cb66af0bf9c45e78f397c8cc3097da52a344de0a76b665298fd2e4fc06b  $BASE/arzu_best.pt" | sha256sum -c -
# All processes inherit isolated transport/DDS. Do not use an existing physical robot graph.
export ROS_DOMAIN_ID=$((60+$$%40))
export GZ_PARTITION="rescue_vla_$(id -u)_$$" IGN_PARTITION="rescue_vla_$(id -u)_$$"
export RESCUE_SIM_SESSION=1
export GZ_SIM_RESOURCE_PATH="$ROOT/sevde_delivery/models:$ROOT/models:$ROOT/sevde_delivery:${GZ_SIM_RESOURCE_PATH:-}"
export QT_X11_NO_MITSHM=1
HEADLESS=0; ARGS=()
while [[ $# -gt 0 ]]; do case "$1" in --headless) HEADLESS=1; shift;; *) ARGS+=("$1"); shift;; esac; done
printf 'SIM_SESSION ROS_DOMAIN_ID=%s GZ_PARTITION=%s\n' "$ROS_DOMAIN_ID" "$GZ_PARTITION"
# Refuse to join a populated domain (ROS graph discovery is allowed a short period).
NODES="$(timeout 12s ros2 node list --no-daemon 2>/dev/null || true)"
if [[ -n "$NODES" ]]; then echo "ROS domain zaten dolu: $NODES"; exit 2; fi
if [[ "$HEADLESS" == 1 ]]; then
  setsid gz sim -s -r -v 3 --headless-rendering "$WORLD" >"$OUT/gazebo.log" 2>&1 9>&- &
else
  setsid gz sim -r -v 3 "$WORLD" >"$OUT/gazebo.log" 2>&1 9>&- &
fi
PIDS+=("$!")
echo 'GAZEBO START'
READY=0
for i in $(seq 1 90); do
  if timeout 4s gz topic -l 2>/dev/null | grep -Fxq '/rescue_ugv/camera'; then READY=1; break; fi
  kill -0 "${PIDS[0]}" 2>/dev/null || { echo 'Gazebo kapandı. gazebo.log'; exit 2; }
  sleep 1
done
[[ "$READY" == 1 ]] || { echo 'Gazebo kamera yayını açılamadı.'; exit 2; }
setsid bash "$START" >"$OUT/start_ros.log" 2>&1 9>&- & PIDS+=("$!")
echo 'ROS START'
READY=0
for i in $(seq 1 80); do
  if timeout 4s ros2 lifecycle get /controller_server 2>/dev/null | grep -Fxq 'active [3]'; then READY=1; break; fi
  sleep 1
done
[[ "$READY" == 1 ]] || { echo 'Nav2 controller active olmadı. start_ros.log'; exit 2; }
# The existing validated bridge is the only permitted source of motor requests.
NODES="$(timeout 12s ros2 node list --no-daemon)"
if ! grep -Fxq '/rescue_nav2_watchdog_bridge' <<< "$NODES"; then
  setsid python3 -u "$BRIDGE" --mode bridge --execute-sim >"$OUT/watchdog_bridge.log" 2>&1 9>&- & PIDS+=("$!")
fi
for n in controller_server planner_server collision_monitor velocity_smoother behavior_server; do
  timeout 15s ros2 lifecycle get "/$n" | grep -Fxq 'active [3]' || { echo "NAV2_ACTIVE_FAIL $n"; exit 2; }
done
for setting in '/controller_server FollowPath.plugin RegulatedPurePursuitController' '/controller_server FollowPath.use_collision_detection True' '/planner_server GridBased.allow_unknown False' '/global_costmap/global_costmap track_unknown_space True'; do
  read -r n key value <<< "$setting"
  timeout 12s ros2 param get "$n" "$key" | tee -a "$OUT/nav2_params.log" | grep -Fq "$value" || { echo "NAV2_PARAM_FAIL $n $key"; exit 2; }
done
# Save existing starter/bridge source for audit, not for training.
cp "$START" "$OUT/start_ros_source.sh"; cp "$BRIDGE" "$OUT/watchdog_bridge_source.py"
echo 'VLA AUTONOMOUS MISSION START'
python -u "$BASE/mission.py" --out "$OUT/mission" "${ARGS[@]}" > >(tee -a "$OUT/mission.log") 2>&1 9>&- & MISSION_PID=$!
set +e; wait "$MISSION_PID"; RC=$?; set -e; MISSION_PID=''
if [[ -f "$OUT/mission/MISSION_REPORT.json" ]]; then
  timeout 15s gz model -m rescue_ugv -p >"$OUT/final_physical_pose.log" 2>&1 || true
  python "$BASE/evaluate.py" "$OUT/mission/MISSION_REPORT.json" "$OUT/final_physical_pose.log" "$WORLD" "$OUT/POSTRUN_EVALUATION.json" || true
fi
exit "$RC"
