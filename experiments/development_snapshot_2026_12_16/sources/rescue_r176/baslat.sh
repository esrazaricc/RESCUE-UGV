#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "$HOME/R176_XXXXXXXX")
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest=$HOME
trap 'python3 -m zipfile -c "$dest/${out##*/}.zip" "$out" && echo KANIT "$dest/${out##*/}.zip"' EXIT
(
if [ "${1:-}" = --check ];then python3 look.py "$out";exit;fi
world="$HOME/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf"

py=""
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" python3;do
 if "$x" -B -c 'from modelpath import runtime;runtime()' 2>"$out/model.log";then py=$(command -v "$x");break;fi
done
if [ -z "$py" ];then echo "HOLD ONNX (numpy, Pillow, onnxruntime veya model.log kontrol edin)";exit 2;fi
/usr/bin/python3 look.py "$out" "$world"
export GZ_SIM_RESOURCE_PATH="$HOME/rescue_ugv/sevde_delivery/models:$HOME/rescue_ugv/sevde_delivery:$HOME/rescue_ugv:${GZ_SIM_RESOURCE_PATH:-}"
failed=0
for id in A003 A001 A002;do
 echo "===== $id ====="
 d="$out/$id"
 if (
  source /opt/ros/jazzy/setup.bash || exit 1
  export ROS_DOMAIN_ID=67 ROS_LOCALHOST_ONLY=1 GZ_PARTITION="r176_${out##*/}_$id"
  /usr/bin/python3 -Bu lab.py "$d"
 ); then echo "CAPTURE $id OK"; else failed=1;fi
 if [ -s "$d/stamps.json" ];then "$py" -Bu analyze.py "$d" || failed=1;fi
done
"$py" -Bu compare.py "$out"
exit "$failed"
) 2>&1|tee "$out/console.log"
