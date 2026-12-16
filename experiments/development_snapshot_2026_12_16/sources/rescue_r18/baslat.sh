#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "$HOME/R18_XXXXXXXX")
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest=$HOME
trap 'python3 -m zipfile -c "$dest/${out##*/}.zip" "$out" && echo KANIT "$dest/${out##*/}.zip"' EXIT
(
sha256sum -c SHA256SUMS --quiet
py=""
for x in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" python3;do
 if "$x" -B -c 'import numpy' 2>/dev/null;then
   py="$x"
   if [ "${1:-}" != --recorded ] && "$x" -B -c 'import PIL,onnxruntime' 2>/dev/null;then
    echo ONNX_CPU_REPLAY
    "$x" -Bu mission.py "$out" --infer
    exit 0
   fi
 fi
done
[ -n "$py" ] || { echo 'NumPy gerekli';exit 2; }
echo R176_RECORDED
"$py" -Bu mission.py "$out"
) 2>&1|tee "$out/console.log"
