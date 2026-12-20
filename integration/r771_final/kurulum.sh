#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
fail() { echo "HATA: $*" >&2; exit 1; }
mode=${1:-install}
case "$mode" in install|--check) ;; *) fail "bash kurulum.sh [--check]" ;; esac
for f in requirements.txt komut_baslat.sh r771_sahra.py drive734.py vla_runtime.py v2.sdf SAHRA_SEVDE_PANEL_V2/panel.html; do
  [[ -s "$f" ]] || fail "Eksik dosya: $f"
done
for model in vla/rescue_vla_masked_initial_v2.onnx {arzu,arzu_v10}/models/{hava_320,hava_yolo11n_640,v4_kara_320}.onnx; do
  [[ -s "$model" ]] || fail "Eksik model: $model"
  if head -c 128 "$model" | grep -aq 'git-lfs.github.com/spec'; then fail "Git LFS modelini indir: $model"; fi
done
[[ -r /opt/ros/jazzy/setup.bash ]] || fail "ROS 2 Jazzy bulunamadı."
source /opt/ros/jazzy/setup.bash
gz sim --versions | grep -E '(^|[[:space:]])8\.' || fail "Gazebo Sim 8 bulunamadı."
/usr/bin/python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))' || fail "Sistem Python 3.12 gerekli."
[[ ! -L .venv ]] || fail ".venv sembolik bağlantı. Paylaşılan ortamı değiştirmemek için temiz kopyada çalıştır."
if [[ ! -e .venv && "$mode" == install ]]; then
  /usr/bin/python3 -m venv --system-site-packages .venv
fi
py=.venv/bin/python
[[ -x "$py" ]] || fail "Yerel .venv bulunamadı."
"$py" - <<'PY'
import sys, pathlib
p=pathlib.Path(".venv").resolve()
if pathlib.Path(sys.prefix).resolve()!=p or sys.version_info[:2]!=(3,12):
    sys.exit("Python 3.12 yerel ortamını kontrol edin.")
if "include-system-site-packages=true" not in (p/"pyvenv.cfg").read_text().replace(" ","").lower():
    sys.exit("Ortam --system-site-packages ile oluşturulmalı.")
PY
if [[ "$mode" == install ]]; then
  "$py" -m pip install -r requirements.txt
fi
"$py" - <<'PY'
import importlib.metadata as meta, pathlib, sys
for line in pathlib.Path("requirements.txt").read_text().splitlines():
    if "==" in line:
        name,version=line.split("==")
        if meta.version(name)!=version: sys.exit("Sürüm uyuşmazlığı: "+line)
import numpy, scipy, PIL, yaml, onnxruntime, cv2
import rclpy, cv_bridge, tf2_ros, sensor_msgs.msg, geometry_msgs.msg, std_msgs.msg, std_srvs.srv
import ament_index_python.packages
print("Python ve ROS içe aktarma kontrolleri geçti.")
PY
bash -n komut_baslat.sh
for t in test_sahra_komut.py test_sahra_web.py test_sahra_web_live.py; do
  "$py" "$t"
done
echo "R771_SETUP_CHECK_OK"
