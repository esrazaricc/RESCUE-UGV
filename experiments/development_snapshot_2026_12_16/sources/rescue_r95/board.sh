#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$HOME/rescue_r7/deps:$HOME/v4_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS --quiet
out="O1_R95_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$out"
trap 'python3 -m zipfile -c "$out.zip" "$out"; echo "KANIT $PWD/$out.zip"' EXIT
if [ "$#" -eq 0 ];then
 src=demo
else
 src="$1"
fi
python3 -Bu detect.py "$src" "$out" BOARD_REPLAY 2>&1 | tee "$out/log.txt"
