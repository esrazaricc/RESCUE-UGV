import argparse
import bisect
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from rosbag2_py import (
    SequentialReader,
    StorageOptions,
    ConverterOptions
)
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist


parser = argparse.ArgumentParser()

parser.add_argument("--bag", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--out", required=True)

args = parser.parse_args()

BASE = Path.home() / "rescue_ugv"
BAG = BASE / args.bag
TASK = BASE / args.task
OUT = BASE / args.out

if not BAG.is_dir():
    raise SystemExit("HATA: Rosbag bulunamadi.")

if not TASK.is_file():
    raise SystemExit("HATA: Gorev JSON bulunamadi.")

if OUT.exists():
    raise SystemExit(
        "HATA: Cikti klasoru zaten mevcut. "
        "Eski veriler korunuyor."
    )

task = json.loads(TASK.read_text(encoding="utf-8"))

if not task.get("instruction"):
    raise SystemExit("HATA: Turkce gorev komutu bulunamadi.")

topics = {
    "/rescue_ugv/camera": (Image, []),
    "/rescue_ugv/scan": (LaserScan, []),
    "/model/rescue_ugv/odometry": (Odometry, []),
    "/rescue_ugv/cmd_vel_request": (Twist, []),
    "/model/rescue_ugv/cmd_vel": (Twist, []),
}

reader = SequentialReader()

reader.open(
    StorageOptions(uri=str(BAG), storage_id="mcap"),
    ConverterOptions("cdr", "cdr")
)

print("ROS 2 kaydi okunuyor...", flush=True)

while reader.has_next():
    topic, raw, stamp = reader.read_next()

    if topic in topics:
        cls, records = topics[topic]
        records.append(
            (stamp, deserialize_message(raw, cls))
        )


def series(topic):
    records = sorted(
        topics[topic][1],
        key=lambda item: item[0]
    )
    return [item[0] for item in records], records


camera_t, cameras = series("/rescue_ugv/camera")
scan_t, scans = series("/rescue_ugv/scan")
odom_t, odoms = series("/model/rescue_ugv/odometry")
request_t, requests = series("/rescue_ugv/cmd_vel_request")
action_t, actions = series("/model/rescue_ugv/cmd_vel")


def previous(times, records, stamp, max_age):
    index = bisect.bisect_right(times, stamp) - 1

    if index < 0:
        return None

    record_stamp, msg = records[index]
    age = (stamp - record_stamp) / 1e9

    if age < 0 or age > max_age:
        return None

    return record_stamp, msg, age


def decode_image(msg):
    encoding = msg.encoding.lower()

    channels = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "mono8": 1,
    }

    if encoding not in channels:
        raise RuntimeError(
            f"Desteklenmeyen kamera formati: {encoding}"
        )

    n = channels[encoding]

    raw = np.frombuffer(msg.data, dtype=np.uint8)
    rows = raw.reshape(msg.height, msg.step)
    pixels = rows[:, :msg.width * n].copy()

    if n == 1:
        return pixels

    frame = pixels.reshape(msg.height, msg.width, n)

    conversions = {
        "rgb8": cv2.COLOR_RGB2BGR,
        "rgba8": cv2.COLOR_RGBA2BGR,
        "bgra8": cv2.COLOR_BGRA2BGR,
    }

    if encoding in conversions:
        frame = cv2.cvtColor(
            frame, conversions[encoding]
        )

    return frame


def lidar_front(msg):
    values = []

    for i, d in enumerate(msg.ranges):
        angle = msg.angle_min + i * msg.angle_increment

        if abs(angle) > math.radians(10):
            continue

        if (
            math.isfinite(d)
            and msg.range_min <= d <= msg.range_max
        ):
            values.append(float(d))

    return round(min(values), 4) if values else None


def get_yaw(msg):
    q = msg.pose.pose.orientation

    return math.atan2(
        2 * (q.w*q.z + q.x*q.y),
        1 - 2 * (q.y*q.y + q.z*q.z)
    )


if not all([cameras, scans, odoms, actions]):
    raise SystemExit(
        "HATA: Kamera, LiDAR, odometri veya "
        "uygulanan hareket verisi eksik."
    )

OUT.mkdir(parents=True)
(OUT / "images").mkdir()

samples = []
counts = Counter()

last_camera = None
start_stamp = cameras[0][0]

for stamp, camera in cameras:

    if last_camera is not None:
        if stamp - last_camera < 150_000_000:
            continue

    last_camera = stamp

    scan = previous(scan_t, scans, stamp, 0.25)
    odom = previous(odom_t, odoms, stamp, 0.10)
    action = previous(action_t, actions, stamp, 0.15)

    if scan is None or odom is None or action is None:
        counts["incomplete_sensor_alignment"] += 1
        continue

    scan_stamp, scan_msg, scan_age = scan
    odom_stamp, odom_msg, odom_age = odom
    action_stamp, action_msg, action_age = action

    # Hareket istegini kamera zamanina gore degil,
    # uygulanan hareketin zamanina gore bul.
    request = previous(
        request_t,
        requests,
        action_stamp,
        0.25
    )

    requested_linear = None
    requested_angular = None
    request_age = None

    if request is not None:
        request_stamp, request_msg, _ = request
        request_age = (stamp - request_stamp) / 1e9

        # Cok eski istegi egitim etiketi sayma.
        if request_age > 0.35:
            request = None
        else:
            requested_linear = float(
                request_msg.linear.x
            )
            requested_angular = float(
                request_msg.angular.z
            )

    applied_linear = float(action_msg.linear.x)
    applied_angular = float(action_msg.angular.z)

    if request is None:
        label_type = "watchdog_or_no_fresh_request"

    elif (
        abs(requested_linear - applied_linear) < 0.001
        and
        abs(requested_angular - applied_angular) < 0.001
    ):
        label_type = "teacher_request_applied"

    else:
        label_type = "request_action_mismatch"

    counts[label_type] += 1

    if (
        abs(applied_linear) > 0.0001
        or abs(applied_angular) > 0.0001
    ):
        counts["nonzero_applied_action"] += 1

    image_name = f"frame_{len(samples)+1:04d}.jpg"
    image_path = OUT / "images" / image_name

    frame = decode_image(camera)

    if not cv2.imwrite(
        str(image_path),
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    ):
        raise RuntimeError("Kamera goruntusu kaydedilemedi.")

    p = odom_msg.pose.pose.position

    sample = {
        "sample_id": len(samples) + 1,
        "source_bag": BAG.name,
        "image": "images/" + image_name,
        "instruction": task["instruction"],
        "bag_timestamp_ns": stamp,
        "time_from_start_s": round(
            (stamp - start_stamp) / 1e9, 4
        ),
        "camera_sim_stamp_ns": (
            camera.header.stamp.sec * 1_000_000_000
            + camera.header.stamp.nanosec
        ),
        "requested_action": {
            "linear_x": requested_linear,
            "angular_z": requested_angular,
            "age_s": (
                round(request_age, 4)
                if request is not None else None
            )
        },
        "applied_action": {
            "linear_x": applied_linear,
            "angular_z": applied_angular,
            "age_s": round(action_age, 4)
        },
        "label_type": label_type,
        "training_candidate": (
            label_type == "teacher_request_applied"
        ),
        "lidar": {
            "front_min_m": lidar_front(scan_msg),
            "age_s": round(scan_age, 4)
        },
        "odometry": {
            "x": round(float(p.x), 4),
            "y": round(float(p.y), 4),
            "yaw_rad": round(get_yaw(odom_msg), 5),
            "age_s": round(odom_age, 4)
        }
    }

    samples.append(sample)


with (OUT / "samples.jsonl").open(
    "w", encoding="utf-8"
) as f:
    for item in samples:
        f.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

summary = {
    "source_bag": BAG.name,
    "instruction": task["instruction"],
    "total_matched_samples": len(samples),
    "teacher_request_applied": counts[
        "teacher_request_applied"
    ],
    "request_action_mismatch": counts[
        "request_action_mismatch"
    ],
    "no_fresh_request": counts[
        "watchdog_or_no_fresh_request"
    ],
    "nonzero_applied_action": counts[
        "nonzero_applied_action"
    ],
    "incomplete_sensor_alignment": counts[
        "incomplete_sensor_alignment"
    ],
    "note": (
        "Training candidates require visual and "
        "temporal review before final acceptance."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== VLA VERI SETI SONUCU ===")
print("Toplam eslestirilen ornek:", len(samples))
print(
    "Ogretici istegi uygulanan:",
    summary["teacher_request_applied"]
)
print(
    "Isteginden farkli uygulanan:",
    summary["request_action_mismatch"]
)
print(
    "Taze hareket istegi olmayan:",
    summary["no_fresh_request"]
)
print(
    "Sifirdan farkli uygulanan hareket:",
    summary["nonzero_applied_action"]
)
print(
    "Eksik sensor eslesmesi:",
    summary["incomplete_sensor_alignment"]
)
print("Cikti:", OUT)
print("Orijinal kayitlar korundu.")
print("Robot hareket ettirilmedi.")
