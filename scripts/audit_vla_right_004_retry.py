import math
from pathlib import Path

from rosbag2_py import (
    SequentialReader,
    StorageOptions,
    ConverterOptions
)
from rclpy.serialization import deserialize_message
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

BAG = Path.home() / (
    "rescue_ugv/data/rosbags/vla_right_004_retry"
)

reader = SequentialReader()
reader.open(
    StorageOptions(uri=str(BAG), storage_id="mcap"),
    ConverterOptions("cdr", "cdr")
)

requests = []
actions = []
odoms = []
cameras = []
lidars = []

while reader.has_next():
    topic, raw, t = reader.read_next()

    if topic == "/rescue_ugv/cmd_vel_request":
        msg = deserialize_message(raw, Twist)
        requests.append((t, msg.linear.x, msg.angular.z))

    elif topic == "/model/rescue_ugv/cmd_vel":
        msg = deserialize_message(raw, Twist)
        actions.append((t, msg.linear.x, msg.angular.z))

    elif topic == "/model/rescue_ugv/odometry":
        msg = deserialize_message(raw, Odometry)
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2 * (q.w*q.z + q.x*q.y),
            1 - 2 * (q.y*q.y + q.z*q.z)
        )

        odoms.append((t, yaw))

    elif topic == "/rescue_ugv/camera":
        cameras.append(t)

    elif topic == "/rescue_ugv/scan":
        lidars.append(t)

right_requests = [
    x for x in requests if x[2] < -0.001
]

right_actions = [
    x for x in actions if x[2] < -0.001
]

print("\n=== VLA DEMO 004 DENETIMI ===")
print("Toplam hareket istegi:", len(requests))
print("Saga donus istegi:", len(right_requests))
print("Toplam uygulanan hiz:", len(actions))
print("Uygulanan saga donus:", len(right_actions))
print("Kamera mesaji:", len(cameras))
print("LiDAR mesaji:", len(lidars))
print("Odometri mesaji:", len(odoms))

if not right_actions:
    raise SystemExit(
        "HATA: Uygulanan saga donus bulunamadi."
    )

start = right_actions[0][0]
end = right_actions[-1][0]

print(
    "En dusuk donus hizi:",
    round(min(x[2] for x in right_actions), 4),
    "rad/s"
)

cameras_during = sum(
    start <= t <= end for t in cameras
)

lidars_during = sum(
    start <= t <= end for t in lidars
)

print("Donus sirasinda kamera:", cameras_during)
print("Donus sirasinda LiDAR:", lidars_during)

stopped = any(
    t > end
    and abs(v) < 0.001
    and abs(w) < 0.001
    for t, v, w in actions
)

print("Donus sonrasi sifir hiz:", stopped)

if odoms:
    before = min(
        odoms,
        key=lambda x: abs(x[0] - start)
    )

    after = min(
        odoms,
        key=lambda x: abs(
            x[0] - (end + 200_000_000)
        )
    )

    delta = math.atan2(
        math.sin(after[1] - before[1]),
        math.cos(after[1] - before[1])
    )

    print(
        "Hareket araligindaki yaklasik donus:",
        round(math.degrees(delta), 3),
        "derece"
    )

print("\n=== SONUC ===")

if (
    right_requests
    and right_actions
    and cameras_during > 0
    and lidars_during > 0
    and odoms
    and stopped
):
    print("Temel saga donus kaydi: BASARILI")
else:
    print("UYARI: Eksik veya uyumsuz veri var.")

print("Robot hareket ettirilmedi.")
