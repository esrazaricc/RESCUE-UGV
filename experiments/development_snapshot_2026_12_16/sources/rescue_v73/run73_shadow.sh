#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=""
for candidate in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" /usr/bin/python3; do
  if [ -x "$candidate" ] && "$candidate" -c 'import torch, numpy, scipy, PIL, onnxruntime' 2>/dev/null; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then echo 'VLA_ENV_NOT_FOUND: torch+numpy+scipy+PIL+onnxruntime gerekli'; exit 1; fi
echo "VLA_PYTHON=$PY"
RUN="$HOME/rescue_blind_v631/runs/v73_shadow_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname "$RUN")"
trap 'echo "RUN=$RUN"; if [ -d "$RUN" ]; then /usr/bin/python3 -m zipfile -c "/mnt/c/Users/Esra/Downloads/V73_$(basename "$RUN").zip" "$RUN"; fi' EXIT
/usr/bin/python3 -u v73_shadow.py capture "$RUN"
"$PY" -u v73_shadow.py evaluate "$RUN"
