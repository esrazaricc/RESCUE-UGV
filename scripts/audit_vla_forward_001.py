from pathlib import Path
from math import hypot
from collections import Counter

from rosbag2_py import (
    SequentialReader,
    StorageOptions,
    ConverterOptions,
)
from rclpy.serialization import deserialize_message
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

bag = Path.home() / "rescue_ugv/data/rosbags/vla_forward_001"

reader = SequentialReader()
reader.open(
    StorageOptions(uri=str(bag), storage_id="mcap"),
    ConverterOptions("cdr", "cdr")
)

requests = []
applied = []
poses = []
camera_times = []
lidar_times = []

print("Rosbag okunuyor...")

while reader.has_next():
    topic, raw, timestamp = reader.read_next()

    if topic == "/rescue_ugv/cmd_vel_request":
        msg = deserialize_message(raw, Twist)
        requests.append(
            (timestamp, msg.linear.x, msg.angular.z)
        )

    elif topic == "/model/rescue_ugv/cmd_vel":
        msg = deserialize_message(raw, Twist)
        applied.append(
            (timestamp, msg.linear.x, msg.angular.z)
        )

    elif topic == "/model/rescue_ugv/odometry":
        msg = deserialize_message(raw, Odometry)
        p = msg.pose.pose.position
        poses.append((timestamp, p.x, p.y))

    elif topic == "/rescue_ugv/camera":
        camera_times.append(timestamp)

    elif topic == "/rescue_ugv/scan":
        lidar_times.append(timestamp)

print("\n=== VLA DEMO 001 DENETIMI ===")
print("Hareket istegi:", len(requests))
print("Uygulanan hiz mesaji:", len(applied))
print("Odometri:", len(poses))

if not requests:
    raise SystemExit(
        "HATA: Kayitta hareket istegi bulunamadi."
    )

t0 = requests[0][0]
t1 = requests[-1][0]

print("\nKAYDEDILEN HAREKET ISTEKLERI:")

for timestamp, linear, angular in requests:
    dt = (timestamp - t0) / 1e9
    print(
        f"  +{dt:.2f} sn | "
        f"ileri={linear:.3f} | donus={angular:.3f}"
    )

window_start = t0 - 500_000_000
window_end = t1 + 2_000_000_000

near_applied = [
    a for a in applied
    if window_start <= a[0] <= window_end
]

moving = [
    a for a in near_applied
    if abs(a[1]) > 0.0001 or abs(a[2]) > 0.0001
]

print("\nHAREKET ARALIGI:")
print("Uygulanan hiz mesaji:", len(near_applied))
print("Sifirdan farkli hiz mesaji:", len(moving))

if moving:
    print(
        "Maksimum ileri hiz:",
        round(max(a[1] for a in moving), 4),
        "m/s"
    )

print(
    "Kamera mesaji:",
    sum(window_start <= t <= window_end
        for t in camera_times)
)

print(
    "LiDAR mesaji:",
    sum(window_start <= t <= window_end
        for t in lidar_times)
)

if poses:
    before = min(
        poses,
        key=lambda p: abs(p[0] - t0)
    )

    after = min(
        poses,
        key=lambda p: abs(
            p[0] - (t1 + 1_000_000_000)
        )
    )

    dx = after[1] - before[1]
    dy = after[2] - before[2]

    print("\nODOMETRI:")
    print("X degisimi:", round(dx, 5), "metre")
    print("Y degisimi:", round(dy, 5), "metre")
    print(
        "Duzlemsel yer degistirme:",
        round(hypot(dx, dy), 5),
        "metre"
    )

print("\nDENETIM TAMAMLANDI")
print("Mevcut rosbag degistirilmedi.")
print("Robota hareket komutu gonderilmedi.")
