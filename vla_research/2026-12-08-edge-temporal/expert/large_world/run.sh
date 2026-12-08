#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HOME/rescue_ugv"
D="${RESCUE_DOWNLOADS:-$HOME/Downloads}"
OUT="$HOME/rescue_expert_large/large_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT"; PID=''; TID=''
cleanup(){
  trap - EXIT INT TERM
  if [[ -n "$TID" ]]; then kill -INT "$TID" 2>/dev/null || true; sleep 1; kill -TERM "$TID" 2>/dev/null || true; fi
  if [[ -n "$PID" ]]; then kill -TERM -- "-$PID" 2>/dev/null || true; sleep 1; kill -KILL -- "-$PID" 2>/dev/null || true; fi
  (cd "$OUT" && zip -qr "$D/RESCUE_BUYUK_DUNYA_UZMAN_KANIT_$(basename "$OUT").zip" .)
  echo "KANIT: $D/RESCUE_BUYUK_DUNYA_UZMAN_KANIT_$(basename "$OUT").zip"
}
trap cleanup EXIT; trap 'exit 130' INT TERM
exec > >(tee -a "$OUT/launcher.log") 2>&1
set +u
source /opt/ros/jazzy/setup.bash
source "$ROOT/.venv_flir/bin/activate"
set -u
export GZ_PARTITION="rescue_expert_isolated_$(id -u)_$$" IGN_PARTITION="rescue_expert_isolated_$(id -u)_$$"
export RESCUE_TEACHER_SIM=1
export GZ_SIM_RESOURCE_PATH="$ROOT/sevde_delivery/models:$ROOT/models:$ROOT/sevde_delivery:${GZ_SIM_RESOURCE_PATH:-}"
PREFIX="/$GZ_PARTITION"
WORLD="$ROOT/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf"
python -c 'from gz.transport13 import Node; from gz.msgs10.odometry_pb2 import Odometry; from gz.msgs10.laserscan_pb2 import LaserScan; from gz.msgs10.twist_pb2 import Twist; from gz.msgs10.pose_v_pb2 import Pose_V; import numpy,PIL,scipy'
(cd "$BASE" && python -m unittest -v test_large)
python "$BASE/teacher.py" --source "$WORLD" --prefix "$PREFIX" --out "$OUT"
setsid gz sim -s -r -v 3 --headless-rendering "$OUT/world.sdf" > "$OUT/gazebo.log" 2>&1 & PID=$!
python -u "$BASE/teacher.py" --out "$OUT" & TID=$!
set +e; wait "$TID"; RC=$?; set -e; TID=''
exit "$RC"
