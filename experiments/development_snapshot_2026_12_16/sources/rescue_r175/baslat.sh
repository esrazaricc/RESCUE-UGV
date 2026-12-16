#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d "$HOME/R175_XXXXXXXX")
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest=$HOME
trap 'python3 -m zipfile -c "$dest/${out##*/}.zip" "$out" && echo KANIT "$dest/${out##*/}.zip"' EXIT
(
py=""
for x in python3 "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python";do
 if "$x" -B -c 'import numpy' 2>/dev/null;then py="$x";break;fi
done
[ -n "$py" ] || { echo 'NumPy gerekli';exit 2; }
"$py" audit.py "$out/recorded.json"
if [ "${1:-}" = "--geometry" ];then exit 0;fi
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" python3;do
 if "$x" -B -c 'import numpy,PIL,onnxruntime' 2>/dev/null;then
  "$x" -Bu audit.py "$out/inference.json" --infer
  exit 0
 fi
done
echo 'GEOMETRY_ONLY / Pillow veya ONNX Runtime eksik';exit 2
) 2>&1 | tee "$out/console.log"
