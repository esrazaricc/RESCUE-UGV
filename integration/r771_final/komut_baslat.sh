#!/bin/bash
set -e
cd "$(dirname "$0")"
if [[ -e R70_STOP ]]; then
  echo "R70_STOP mevcut. Önce önceki simülasyonun kapandığını doğrulayın; sonra bu dosyayı kaldırın."
  exit 2
fi
source /opt/ros/jazzy/setup.bash
export PATH="$PWD/.venv/bin:$PATH"
exec .venv/bin/python -u r771_sahra.py --gazebo "$@"
