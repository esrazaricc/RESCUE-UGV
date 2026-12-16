#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS --quiet
py=""
for exe in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/fusion_v3_dev/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" python3; do
 if "$exe" -c 'import onnxruntime,numpy' 2>/dev/null; then py=$(command -v "$exe");break;fi
done
if [ -z "$py" ]; then echo 'R9.3 Python ortamı bulunamadı';exit 1;fi
if [ "$1" = --self-test ]; then exec "$py" -B test94.py;fi
if [ "$#" -ne 0 ];then echo 'bash run.sh veya bash run.sh --self-test';exit 1;fi
name="R94_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p runs
out="$PWD/runs/$name"
mkdir "$out"
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$PWD/runs"
pack(){
 /usr/bin/python3 -m zipfile -c "$dest/$name.zip" "$out" && echo "KANIT $dest/$name.zip"
}
trap pack EXIT
(
 "$py" -B test94.py
 source /opt/ros/jazzy/setup.bash
 export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
 echo "Domain $ROS_DOMAIN_ID"
 /usr/bin/python3 -Bu capture.py "$out" "$py"
) 2>&1 | tee "$out/console.log"
