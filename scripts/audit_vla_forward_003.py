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

BAG = Path.home() / "rescue_ugv/data/rosbags/vla_forward_003"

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
        p = msg.pose.pose.position
        odoms.append((t, p.x, p.y))

    elif topic == "/rescue_ugv/camera":
        cameras.append(t)

    elif topic == "/rescue_ugv/scan":
        lidars.append(t)

forward_requests = [
    x for x in requests if x[1] > 0.001
]

forward_actions = [
    x for x in actions if x[1] > 0.001
]

print("\n=== VLA DEMO 003 DENETIMI ===")
print("Toplam hareket istegi:", len(requests))
print("Ileri hareket istegi:", len(forward_requests))
print("Toplam uygulanan hiz:", len(actions))
print("Uygulanan ileri hareket:", len(forward_actions))

if not forward_actions:
    raise SystemExit("HATA: Uygulanan ileri hareket bulunamadi.")

start = forward_actions[0][0]
end = forward_actions[-1][0]

print(
    "En yuksek uygulanan ileri hiz:",
    round(max(x[1] for x in forward_actions), 4),
    "m/s"
)

print(
    "Ileri hareket araliginda kamera:",
    sum(start <= t <= end for t in cameras)
)

print(
    "Ileri hareket araliginda LiDAR:",
    sum(start <= t <= end for t in lidars)
)

stopped = any(
    t > end and abs(v) < 0.001 and abs(w) < 0.001
    for t, v, w in actions
)

print("Hareketten sonra sifir hiz:", stopped)

if odoms:
    before = min(odoms, key=lambda x: abs(x[0] - start))
    after = min(
        odoms,
        key=lambda x: abs(x[0] - (end + 200_000_000))
    )

    distance = math.hypot(
        after[1] - before[1],
        after[2] - before[2]
    )

    print(
        "Hareket araligindaki ilerleme:",
        round(distance, 4),
        "m"
    )

print("\n=== SONUC ===")

if (
    forward_requests
    and forward_actions
    and stopped
    and any(start <= t <= end for t in cameras)
    and any(start <= t <= end for t in lidars)
):
    print("Temel hareket kaydi kontrolu: BASARILI")
else:
    print("UYARI: Eksik veya uyumsuz veri var.")

print("Robot hareket ettirilmedi.")
