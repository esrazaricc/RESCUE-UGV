#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS --quiet
name="R95_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p runs
out="$PWD/runs/$name"
mkdir "$out"
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$PWD/runs"
trap '/usr/bin/python3 -m zipfile -c "$dest/$name.zip" "$out"; echo "KANIT $dest/$name.zip"' EXIT
(
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=""
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" python3;do
 if "$x" -B -c 'import detect,onnxruntime' 2>/dev/null;then py=$(command -v "$x");break;fi
done
(
 source /opt/ros/jazzy/setup.bash
 export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
 echo "DOMAIN $ROS_DOMAIN_ID"
 /usr/bin/python3 -c 'from rclpy.utilities import get_rmw_implementation_identifier;print(get_rmw_implementation_identifier())' || true
 sysctl net.core.rmem_max net.core.wmem_max || true
 /usr/bin/python3 -Bu capture.py "$out"
)
if [ -z "$py" ];then echo "ONNX ortamı bulunamadı. Kayıt kartta da işlenebilir.";exit 2;fi
"$py" -Bu detect.py "$out" "$out" GAZEBO_CAPTURE
) 2>&1 | tee "$out/console.log"
