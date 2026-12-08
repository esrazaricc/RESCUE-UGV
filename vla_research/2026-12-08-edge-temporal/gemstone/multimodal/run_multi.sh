#!/usr/bin/env bash
set -eo pipefail
BASE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HOME/rescue_ugv"
D="${RESCUE_DOWNLOADS:-$HOME/Downloads}"
OUT="$HOME/rescue_edge_multi_runs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT"
PID=''
cleanup(){
  trap - EXIT INT TERM
  if [[ -n "$PID" ]]; then kill -TERM -- "-$PID" 2>/dev/null || true; sleep 1; kill -KILL -- "-$PID" 2>/dev/null || true; fi
  (cd "$OUT" && zip -qr "$OUT/evidence.tmp.zip" . -x evidence.tmp.zip && mv -f "$OUT/evidence.tmp.zip" "$D/GEMSTONE_MULTIMODAL_KANIT.zip") || true
  echo "Result: $D/GEMSTONE_MULTIMODAL_KANIT.zip"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
exec > >(tee -a "$OUT/launcher.log") 2>&1
source /opt/ros/jazzy/setup.bash
source "$ROOT/.venv_flir/bin/activate"
WORLD="$ROOT/sevde_delivery/worlds/rescue_thermal_positive.sdf"
[[ -f "$WORLD" ]]
python -c 'from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image; import PIL,numpy'
scp -o BatchMode=yes -i "${GEMSTONE_SSH_KEY:-$HOME/.ssh/t3_gemstone}" -P "${GEMSTONE_SSH_PORT:-2222}" "$BASE/edge_multi.py" "$BASE/fusion.py" "${GEMSTONE_SSH_TARGET:?Set GEMSTONE_SSH_TARGET}":~/rescue_edge/
export GZ_PARTITION="rescue_edge_live_$(id -u)_$$" IGN_PARTITION="rescue_edge_live_$(id -u)_$$"
export GZ_SIM_RESOURCE_PATH="$ROOT/sevde_delivery/models:$ROOT/models:$ROOT/sevde_delivery:${GZ_SIM_RESOURCE_PATH:-}"
cd "$ROOT"
setsid gz sim -s -r -v 3 --headless-rendering "$WORLD" >"$OUT/gazebo.log" 2>&1 & PID=$!
python -u "$BASE/multi_client.py" --out "$OUT" "$@"
