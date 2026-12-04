import bisect
import csv
import math
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry

ROOT = Path.home() / "rescue_ugv"

BAG = ROOT / "data/rosbags/pilot_motion_001"
OUT = ROOT / "data/integrated/gazebo_motion_001_synced.csv"

CAMERA_TOPIC = "/rescue_ugv/camera"
SCAN_TOPIC = "/rescue_ugv/scan"
ODOM_TOPIC = "/model/rescue_ugv/odometry"

# Izin verilen en buyuk zaman farklari
SCAN_LIMIT_NS = 300_000_000
ODOM_LIMIT_NS = 100_000_000


def stamp_ns(msg):
    stamp = msg.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def get_yaw(q):
    return math.degrees(math.atan2(
        2 * (q.w * q.z + q.x * q.y),
        1 - 2 * (q.y * q.y + q.z * q.z)
    ))


def front_hit(scan):
    """On taraftaki gecerli en yakin engel mesafesi."""
    distances = []

    for i, distance in enumerate(scan.ranges):
        angle = scan.angle_min + i * scan.angle_increment
        angle = math.atan2(math.sin(angle), math.cos(angle))

        if abs(angle) > math.radians(20):
            continue

        if (
            math.isfinite(distance)
            and scan.range_min <= distance <= scan.range_max
        ):
            distances.append(distance)

    # Bos deger: gecerli bir engel olcumu bulunamadi.
    return round(min(distances), 3) if distances else ""


def closest(records, timestamps, target):
    if not records:
        return None, None

    i = bisect.bisect_left(timestamps, target)
    candidates = []

    if i < len(records):
        candidates.append(records[i])

    if i > 0:
        candidates.append(records[i - 1])

    result = min(candidates, key=lambda r: abs(r[0] - target))
    difference_ms = abs(result[0] - target) / 1_000_000

    return result, difference_ms


if OUT.exists():
    raise SystemExit(
        "HATA: Cikti dosyasi zaten var. Uzerine yazilmadi."
    )

reader = rosbag2_py.SequentialReader()

reader.open(
    rosbag2_py.StorageOptions(
        uri=str(BAG),
        storage_id="mcap"
    ),
    rosbag2_py.ConverterOptions("cdr", "cdr")
)

cameras = []
scans = []
odometry = []

print("ROS 2 Bag okunuyor...")

while reader.has_next():
    topic, data, received_time = reader.read_next()

    if topic == CAMERA_TOPIC:
        msg = deserialize_message(data, Image)
        cameras.append((
            stamp_ns(msg),
            msg.width,
            msg.height
        ))

    elif topic == SCAN_TOPIC:
        msg = deserialize_message(data, LaserScan)
        scans.append((
            stamp_ns(msg),
            front_hit(msg)
        ))

    elif topic == ODOM_TOPIC:
        msg = deserialize_message(data, Odometry)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        odometry.append((
            stamp_ns(msg),
            p.x,
            p.y,
            get_yaw(q)
        ))

cameras.sort()
scans.sort()
odometry.sort()

scan_times = [s[0] for s in scans]
odom_times = [o[0] for o in odometry]

OUT.parent.mkdir(parents=True, exist_ok=True)

matched = 0
needs_review = 0

fields = [
    "frame_id",
    "camera_sim_time_s",
    "width",
    "height",
    "scan_diff_ms",
    "odom_diff_ms",
    "front_hit_m",
    "robot_x",
    "robot_y",
    "robot_yaw_deg",
    "sync_status"
]

with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for number, camera in enumerate(cameras, start=1):
        t, width, height = camera

        scan, scan_diff = closest(scans, scan_times, t)
        odom, odom_diff = closest(odometry, odom_times, t)

        scan_ok = (
            scan is not None
            and scan_diff * 1_000_000 <= SCAN_LIMIT_NS
        )

        odom_ok = (
            odom is not None
            and odom_diff * 1_000_000 <= ODOM_LIMIT_NS
        )

        ok = scan_ok and odom_ok

        if ok:
            matched += 1
        else:
            needs_review += 1

        writer.writerow({
            "frame_id": f"motion_{number:05d}",
            "camera_sim_time_s": round(t / 1e9, 6),
            "width": width,
            "height": height,
            "scan_diff_ms": (
                round(scan_diff, 2) if scan_diff is not None else ""
            ),
            "odom_diff_ms": (
                round(odom_diff, 2) if odom_diff is not None else ""
            ),
            "front_hit_m": scan[1] if scan_ok else "",
            "robot_x": round(odom[1], 4) if odom_ok else "",
            "robot_y": round(odom[2], 4) if odom_ok else "",
            "robot_yaw_deg": round(odom[3], 3) if odom_ok else "",
            "sync_status": "matched" if ok else "review"
        })

print("\nSENSOR ESLESTIRME RAPORU")
print("=" * 40)
print("Kamera mesaji:", len(cameras))
print("LiDAR mesaji:", len(scans))
print("Odometri mesaji:", len(odometry))
print("Eslesen kamera kaydi:", matched)
print("Kontrol gerektiren:", needs_review)
print("CSV:", OUT)
print("ISLEM TAMAMLANDI")
