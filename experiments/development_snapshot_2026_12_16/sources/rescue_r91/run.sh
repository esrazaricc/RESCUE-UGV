#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
for py in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" python3; do
 if "$py" -c 'import onnxruntime,numpy' 2>/dev/null; then
  "$py" evaluate91.py
  path="/mnt/c/Users/Esra/Downloads"
  if [ -d "$path" ]; then cp R91_RESULT.json "$path/R91_RESULT.json"; fi
  exit 0
 fi
done
echo 'NumPy ve ONNX Runtime bulunan Python ortamı gerekli'
exit 1
