#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$PWD"
out=$(mktemp -d "$dest/R19_XXXXXXXX")
trap 'python3 -m zipfile -c "$out.zip" "$out" && echo KANIT "$out.zip"' EXIT
(
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo 'R19 PLAN ONLY / NO MOTION'
if [ "${1:-}" = "--check" ]; then
 cp check/* "$out/"
 cp "$out/v62_replay.json" "$out/inventory.json"
 python3 -Bu plan.py "$out" offline
 exit 0
fi
if [ "${1:-}" != --live ] || [ "$#" -ne 1 ]; then echo "HOLD use --live or --check";exit 2;fi
py=""
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" python3;do
 if (cd v62 && "$x" -B -c 'import inventory,onnxruntime,PIL' 2>/dev/null);then py=$(command -v "$x");break;fi
done
if [ -z "$py" ];then echo "HOLD ONNX ortamı yok";exit 2;fi
(
source /opt/ros/jazzy/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
/usr/bin/python3 -Bu preflight.py "$out"
/usr/bin/python3 -Bu v62/capture.py "$out"
)
"$py" -Bu v62/observe.py "$out" GAZEBO_ROS_CAPTURE
source /opt/ros/jazzy/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
/usr/bin/python3 -Bu plan.py "$out" live
) 2>&1 | tee "$out/console.log"
