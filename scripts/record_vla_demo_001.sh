#!/usr/bin/env bash
set -eo pipefail

cd "$HOME/rescue_ugv"
source /opt/ros/jazzy/setup.bash
set -u

BAG="data/rosbags/vla_forward_001"
META="data/vla_tasks/vla_forward_001.json"
BAG_PID=""

if [[ -e "$BAG" || -e "$META" ]]; then
    echo "HATA: Bu deney zaten kaydedilmis."
    echo "Mevcut veriler korunuyor."
    exit 1
fi

echo "=== VLA DEMO 001 ==="
echo "LiDAR kontrol ediliyor..."

LIDAR=$(timeout 10s python3 scripts/check_front_lidar.py)
echo "$LIDAR"

DISTANCE=$(echo "$LIDAR" | sed -n \
    's/.*En yakin engel: \([0-9.]*\) metre/\1/p')

python3 - "$DISTANCE" <<'PY'
import sys
try:
    distance = float(sys.argv[1])
except (ValueError, IndexError):
    raise SystemExit("HATA: LiDAR mesafesi okunamadi.")

if distance < 1.2:
    raise SystemExit(
        "HATA: On mesafe 1.2 metreden az. Hareket iptal."
    )

print("LiDAR on kontrolu uygun.")
PY

SUBS=$(ros2 topic info /rescue_ugv/cmd_vel_request \
    | awk '/Subscription count:/ {print $3}')

if [[ "${SUBS:-0}" -lt 1 ]]; then
    echo "HATA: Safety Watchdog aboneligi bulunamadi."
    exit 1
fi

echo "Safety Watchdog baglantisi bulundu."

mkdir -p data/rosbags data/vla_tasks

cleanup() {
    set +e

    ros2 topic pub --once \
      /rescue_ugv/cmd_vel_request \
      geometry_msgs/msg/Twist \
      '{linear: {x: 0.0}, angular: {z: 0.0}}' \
      >/dev/null 2>&1

    if [[ -n "$BAG_PID" ]] && \
       kill -0 "$BAG_PID" 2>/dev/null; then
        kill -INT "$BAG_PID"
        wait "$BAG_PID"
    fi
    BAG_PID=""
}

trap cleanup EXIT

echo "ROS 2 kaydi baslatiliyor..."

ros2 bag record \
  -o "$BAG" \
  /rescue_ugv/camera \
  /rescue_ugv/scan \
  /model/rescue_ugv/odometry \
  /rescue_ugv/cmd_vel_request \
  /model/rescue_ugv/cmd_vel \
  > data/vla_tasks/vla_forward_001_record.log 2>&1 &

BAG_PID=$!

sleep 3

if ! kill -0 "$BAG_PID" 2>/dev/null; then
    echo "HATA: ROS 2 kaydi baslatilamadi."
    exit 1
fi

echo "Kisa ileri hareket basliyor..."

ros2 topic pub \
  --rate 10 \
  --times 12 \
  /rescue_ugv/cmd_vel_request \
  geometry_msgs/msg/Twist \
  '{linear: {x: 0.06}, angular: {z: 0.0}}'

echo "Durma komutu gonderiliyor..."

ros2 topic pub --once \
  /rescue_ugv/cmd_vel_request \
  geometry_msgs/msg/Twist \
  '{linear: {x: 0.0}, angular: {z: 0.0}}'

sleep 3

cleanup
trap - EXIT

python3 - <<'PY'
import json
from pathlib import Path
from datetime import datetime, timezone

metadata = {
    "demo_id": "vla_forward_001",
    "language": "tr",
    "instruction": (
        "Onundeki alan uygunsa kisa mesafe ilerle ve dur."
    ),
    "demonstration_type": "scripted_safe_forward",
    "requested_linear_x": 0.06,
    "requested_angular_z": 0.0,
    "request_rate_hz": 10,
    "request_count": 12,
    "safety_controller": "lidar_safety_watchdog",
    "observation": "gazebo_rgb_lidar_odometry",
    "action_source": "scripted_teacher",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "rosbag": "data/rosbags/vla_forward_001"
}

path = Path("data/vla_tasks/vla_forward_001.json")
path.write_text(
    json.dumps(
        metadata,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nVLA GOSTERIM METADATA KAYDEDILDI")
print(path)
PY

echo
echo "=== ROSBAG OZETI ==="
ros2 bag info "$BAG"

echo
echo "VLA DEMO 001 TAMAMLANDI"
