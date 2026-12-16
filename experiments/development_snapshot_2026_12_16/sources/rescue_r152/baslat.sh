#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$PWD"
out=$(mktemp -d "$dest/R152_XXXXXXXX")
trap 'python3 -m zipfile -c "$out.zip" "$out" && echo KANIT "$out.zip"' EXIT
(
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=""
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" python3;do
 if (cd v62 && "$x" -B -c 'import inventory,onnxruntime,PIL' 2>/dev/null);then py=$(command -v "$x");break;fi
done
if [ -z "$py" ];then echo "HOLD ONNX ortamı yok";exit 2;fi
case "${1:-}" in
 --replay) mode=R96_REPLAY;cp replay/* "$out/" ;;
 "") mode=GAZEBO_ROS_CAPTURE
 (
 source /opt/ros/jazzy/setup.bash
 export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ROS_LOCALHOST_ONLY=1
 /usr/bin/python3 -Bu v62/capture.py "$out"
 ) ;;
 *) echo "bash baslat.sh [--replay]";exit 2 ;;
esac
"$py" -Bu v62/observe.py "$out" "$mode"
if /usr/bin/python3 -c 'import scipy' 2>/dev/null; then scorer=/usr/bin/python3; else scorer=python3;fi
"$scorer" -Bu compare.py "$out" || { echo 'HOLD REFERENCE_UNAVAILABLE, inventory.json korundu';exit 3; }
) 2>&1 | tee "$out/console.log"
