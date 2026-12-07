#!/usr/bin/env bash
set -eo pipefail
BASE="$(cd "$(dirname "$0")" && pwd)"
export RESCUE_ROOT="${RESCUE_ROOT:-$(cd "$BASE/../.." && pwd)}"
cd "$RESCUE_ROOT"
source /opt/ros/jazzy/setup.bash
exec 9>"$BASE/.v53.lock"
flock -n 9 || { echo V53_ALREADY_RUNNING; exit 2; }
for n in controller_server planner_server collision_monitor velocity_smoother; do
  timeout 10s ros2 lifecycle get /"$n" | grep -Fxq 'active [3]' || { echo "NOT ACTIVE: $n"; exit 2; }
done
ros2 param get /controller_server FollowPath.plugin | grep -Fq 'RegulatedPurePursuitController' || exit 2
ros2 param get /controller_server FollowPath.use_collision_detection | grep -Fq 'True' || exit 2
ros2 param get /planner_server GridBased.allow_unknown | grep -Fq 'False' || exit 2
NODES="$(timeout 10s ros2 node list)"
if grep -Fxq '/rescue_vla_nav2_search' <<< "$NODES"; then echo 'Baska arama sureci var'; exit 2; fi
[[ "$(grep -Fxc '/rescue_nav2_watchdog_bridge' <<< "$NODES")" == 1 ]] || { echo 'Tek hareket koprusu gerekli'; exit 2; }
ros2 param get /local_costmap/local_costmap global_frame | grep -Fq "rescue_ugv/odom" || { echo "LOCAL COSTMAP FRAME FAIL"; exit 2; }
OUT="$PWD/test_sonuclari/aerial_fusion_v53/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
source "${RESCUE_VENV:-$RESCUE_ROOT/.venv_flir}/bin/activate"
python3 "$RESCUE_ROOT/rescue_hareket_duzeltme/check_scan.py" | tee "$OUT/scan.log"
for t in rgb depth; do
  gz topic -l | grep -Fx "/aerial/$t" >/dev/null || { echo "GZ TOPIC MISSING $t"; exit 2; }
  INFO="$(timeout 10s ros2 topic info "/aerial/$t" 2>&1 || true)"
  if grep -Eq 'Publisher count: [1-9]' <<< "$INFO"; then echo "Existing aerial publisher: $t"; exit 2; fi
done
# Native Gazebo transport avoids moving full RGB/depth images through DDS.
MODE="${RESCUE_CAMERA_MODE:-native}"
if [[ "$MODE" == auto || "$MODE" == native ]]; then
  if python3 -c 'from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image' > "$OUT/native_import.log" 2>&1; then
    MODE=native
  elif [[ "$MODE" == native ]]; then
    cat "$OUT/native_import.log"; echo 'NATIVE_BINDINGS_UNAVAILABLE'; exit 2
  else
    MODE=ros
  fi
fi
export RESCUE_CAMERA_MODE="$MODE"
echo "CAMERA_MODE: $MODE"
export RESCUE_PREFLIGHT_ONLY="${RESCUE_PREFLIGHT_ONLY:-1}"
echo "RESCUE_PREFLIGHT_ONLY: $RESCUE_PREFLIGHT_ONLY"
[[ "$RESCUE_PREFLIGHT_ONLY" == 0 || "$RESCUE_PREFLIGHT_ONLY" == 1 ]] || exit 2
export RESCUE_RESUME=0
ros2 param get /global_costmap/global_costmap obstacle_layer.scan.inf_is_valid | grep -Fq 'True' || { echo 'GLOBAL_INF_IS_VALID_FAIL'; exit 2; }
ros2 param get /global_costmap/global_costmap track_unknown_space | grep -Fq 'True' || { echo 'GLOBAL_UNKNOWN_TRACKING_FAIL'; exit 2; }
ros2 param get /controller_server general_goal_checker.xy_goal_tolerance | tee "$OUT/initial_tolerance.log" | python3 -c 'import sys; v=float(sys.stdin.read().strip().split(":")[-1]); assert 0<v<=.15' || exit 2

PIDS=()
cleanup(){ for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null || true; done; }
if [[ "$MODE" == ros ]]; then
  BRIDGE="$(ros2 pkg prefix ros_gz_bridge)/lib/ros_gz_bridge/parameter_bridge"
  for t in rgb depth; do
    "$BRIDGE" "/aerial/$t@sensor_msgs/msg/Image[gz.msgs.Image" --ros-args -r "__node:=rescue_aerial_${t}_bridge" > "$OUT/aerial_${t}_bridge.log" 2>&1 &
    PIDS+=("$!")
  done
elif [[ "$MODE" != native ]]; then echo 'INVALID CAMERA_MODE'; exit 2; fi
# Evaluation only, never used by the route runner.
trap cleanup EXIT
(timeout 15s gz model -m rescue_ugv -p || true) > "$OUT/initial_physical_pose.log" 2>&1
if [[ -f "$PWD/rescue_nav2_otonom_arama.py" ]]; then
  cp "$PWD/rescue_nav2_otonom_arama.py" "$OUT/route_validator_source.py"
fi
set +e
python3 -u "$BASE/track_stage.py" 2>&1 | tee "$OUT/stage.log"
RC=${PIPESTATUS[0]}
set -e
if [[ "$RC" == 0 && "$RESCUE_PREFLIGHT_ONLY" == 0 ]]; then
  if grep -q '^V53_STAGE_SENSOR_VERIFIED ' "$OUT/stage.log" && grep -q '^FINAL_ODOM_STOP {"verified": true}' "$OUT/stage.log" && grep -Eq '^V53_TOLERANCE_(RESTORED|UNCHANGED)' "$OUT/stage.log"; then
    echo 'V53_MISSION_PASS' | tee -a "$OUT/stage.log"
  else
    echo 'V53_MISSION_NOT_VERIFIED' | tee -a "$OUT/stage.log"; RC=4
  fi
fi
cleanup
trap - EXIT
(timeout 15s gz model -m rescue_ugv -p || true) > "$OUT/final_physical_pose.log" 2>&1
for f in watchdog nav2 localizer; do if [[ -f test_sonuclari/low_lidar_rpp/$f.log ]]; then tail -n 300 test_sonuclari/low_lidar_rpp/$f.log > "$OUT/$f.log"; fi; done
python3 - "$OUT" <<'PY'
from pathlib import Path
import sys,zipfile
import os
p=Path(sys.argv[1]);d=Path(os.environ.get('RESCUE_EVIDENCE_ZIP', str(p.parent/'RESCUE_HAVA_FUZYON_V53_KANIT.zip'))).expanduser()
d.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED) as z:
 for f in p.iterdir():z.write(f,f.name)
print('KANIT ZIP:',d)
PY
exit "$RC"
