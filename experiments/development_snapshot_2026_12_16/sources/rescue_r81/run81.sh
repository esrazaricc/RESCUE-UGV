#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/rescue_r8_stop"
PY=""
for candidate in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" /usr/bin/python3; do
  if [ -x "$candidate" ] && "$candidate" -c 'import torch, numpy, scipy, PIL, onnxruntime' 2>/dev/null; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then echo 'VLA_ENV_NOT_FOUND: torch+numpy+scipy+PIL+onnxruntime gerekli'; exit 1; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT="/mnt/c/Users/Esra/Downloads"
[ -d "$OUT" ] || OUT="$PWD"
TAG="$OUT/R81_$(date +%Y%m%d_%H%M%S)"
"$PY" -u "$HERE/compare81.py" "$TAG.json" 2>&1 | tee "$TAG.log"
echo "SONUÇ $TAG.json"
