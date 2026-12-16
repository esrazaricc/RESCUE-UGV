#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=""
for candidate in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" /usr/bin/python3; do
 if [ -x "$candidate" ] && "$candidate" -c 'import torch, numpy, scipy, PIL' 2>/dev/null; then PY="$candidate"; break; fi
done
[ -n "$PY" ] || { echo VLA_ENV_NOT_FOUND; exit 1; }
CAP="$HOME/rescue_blind_v631/runs/v73_shadow_20261215_023243/VERIFY_CAPTURE.json"
OUT="/mnt/c/Users/Esra/Downloads/V74_MODEL_KARSILASTIRMA.json"
"$PY" -u compare74.py "$CAP" "$OUT"
