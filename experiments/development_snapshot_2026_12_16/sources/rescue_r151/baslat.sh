#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/usr/bin/python3
if ! "$py" -c 'import numpy, scipy' 2>/dev/null; then py=python3; fi
"$py" -u run.py "$@"
