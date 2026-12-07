#!/usr/bin/env bash
set -eo pipefail
cd "$HOME/rescue_ugv"
source /opt/ros/jazzy/setup.bash
OUT="$PWD/test_sonuclari/normal_physics/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
{
 echo '=== WORLD / MODELS ==='
 timeout 15s gz model --list || true
 for m in rescue_ugv a1_extra_part_08 a1_extra_part_09 a1_extra_part_14; do
  echo "=== POSE $m ==="; timeout 15s gz model -m "$m" -p || true
 done
 echo '=== TOPICS ==='; gz topic -l
 echo '=== ROBOT POSE AFTER 5s (no motion command) ==='; sleep 5; timeout 15s gz model -m rescue_ugv -p || true
 echo '=== SIM STATS (5 sec) ==='; timeout 5s gz topic -e -t /world/rescue_disaster_30x30_v4/stats || true
 echo '=== ROS NODES ==='; timeout 10s ros2 node list || true
} 2>&1 | tee "$OUT/runtime.log"
if [[ -f test_sonuclari/normal_physics/gazebo.log ]]; then cat test_sonuclari/normal_physics/gazebo.log > "$OUT/gazebo_tail.log"; fi
cp "$HOME/rescue_fizik_normal/manifest.json" "$OUT/manifest.json"
python3 - "$OUT" <<'PY'
from pathlib import Path
import zipfile,sys
import os
p=Path(sys.argv[1])
d=Path(os.environ.get("RESCUE_NORMAL_EVIDENCE_ZIP", str(p.parent / "RESCUE_NORMAL_TEST_KANIT.zip"))).expanduser()
d.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED) as z:
 for f in p.iterdir():z.write(f,f.name)
print('KANIT ZIP:',d)
PY
