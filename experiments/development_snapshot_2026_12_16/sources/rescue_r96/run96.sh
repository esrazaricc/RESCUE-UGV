#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$PWD"
out=$(mktemp -d "$PWD/R96_XXXXXXXX")
trap '/usr/bin/python3 -m zipfile -c "$dest/${out##*/}.zip" "$out"; echo "KANIT $dest/${out##*/}.zip"' EXIT
(
 (cd v62 && sha256sum -c SHA256SUMS.txt --quiet)
 root=$(/usr/bin/python3 -c 'import json;print(json.load(open("board_mission.json"))["registration"]["source"])')
 world="${RESCUE_WORLD_FILE:-$HOME/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf}"
 echo "WORLD $world"
 rc=0
 /usr/bin/python3 -Bu check.py "$out" "$world" "$root" || rc=$?
 if [ -f "$out/rows.json" ];then
  for py in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" python3;do
    if "$py" -c 'import numpy,onnxruntime,PIL' 2>/dev/null;then
      "$py" -Bu v62/replay96.py "$out" || rc=3
      exit "$rc"
    fi
  done
  echo 'ONNX environment missing'
  exit 4
 fi
 exit "$rc"
) 2>&1 | tee "$out/log.txt"
