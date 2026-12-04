import math
from collections import Counter
from pathlib import Path

from rosbag2_py import (
    SequentialReader,
    StorageOptions,
    ConverterOptions
)
from rclpy.serialization import deserialize_message
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

BAG = Path.home() / "rescue_ugv/data/rosbags/vla_left_002"

if not BAG.is_dir():
    raise SystemExit("HATA: VLA Demo 002 kaydi bulunamadi.")

reader = SequentialReader()

reader.open(
    StorageOptions(uri=str(BAG), storage_id="mcap"),
    ConverterOptions("cdr", "cdr")
)

counts = Counter()
requests = []
applied = []
odom = []
cameras = []
lidars = []

while reader.has_next():
    topic, raw, timestamp = reader.read_next()
    counts[topic] += 1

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
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2 * (q.w*q.z + q.x*q.y),
            1 - 2 * (q.y*q.y + q.z*q.z)
        )

        odom.append((timestamp, yaw))

    elif topic == "/rescue_ugv/camera":
        cameras.append(timestamp)

    elif topic == "/rescue_ugv/scan":
        lidars.append(timestamp)

turn_requests = [
    x for x in requests if x[2] > 0.0001
]

turn_actions = [
    x for x in applied if x[2] > 0.0001
]

stop_actions = [
    x for x in applied
    if abs(x[1]) < 0.0001
    and abs(x[2]) < 0.0001
]

print("\n=== VLA DEMO 002 DENETIMI ===")

print("Toplam mesaj:", sum(counts.values()))
print("Kamera mesaji:", len(cameras))
print("LiDAR mesaji:", len(lidars))
print("Odometri mesaji:", len(odom))

print("\n=== HAREKET ANALIZI ===")

print("Toplam hareket istegi:", len(requests))
print("Sola donus istegi:", len(turn_requests))
print("Uygulanan hiz mesaji:", len(applied))
print("Uygulanan sola donus mesaji:", len(turn_actions))
print("Sifir hiz mesaji:", len(stop_actions))

if turn_actions:
    start = turn_actions[0][0]
    end = turn_actions[-1][0]

    print(
        "Maksimum donus hizi:",
        round(max(x[2] for x in turn_actions), 4),
        "rad/s"
    )

    print(
        "Donus sirasinda kamera:",
        sum(start <= t <= end for t in cameras)
    )

    print(
        "Donus sirasinda LiDAR:",
        sum(start <= t <= end for t in lidars)
    )

    stopped_after = any(
        t > end
        and abs(linear) < 0.0001
        and abs(angular) < 0.0001
        for t, linear, angular in applied
    )

    print(
        "Donus sonrasi sifir hiz komutu:",
        stopped_after
    )

    if odom:
        before = min(
            odom,
            key=lambda x: abs(x[0] - start)
        )

        after = min(
            odom,
            key=lambda x: abs(
                x[0] - (end + 200_000_000)
            )
        )

        delta = math.atan2(
            math.sin(after[1] - before[1]),
            math.cos(after[1] - before[1])
        )

        print(
            "Hareket araliginda yaklasik donus:",
            round(math.degrees(delta), 3),
            "derece"
        )
else:
    print("UYARI: Pozitif donus komutu bulunamadi.")

print("\n=== SONUC ===")

if turn_requests and turn_actions and cameras and lidars and odom:
    print("Temel VLA kayit kontrolleri: BASARILI")
    print("Detayli zaman eslestirmesi henuz yapilmadi.")
else:
    print("UYARI: Kayitta eksik veri tespit edildi.")

print("DENETIM TAMAMLANDI")
