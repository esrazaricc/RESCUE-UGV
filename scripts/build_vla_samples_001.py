import bisect
import json
import math
from pathlib import Path

import cv2
import numpy as np

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

BASE = Path.home() / "rescue_ugv"
BAG = BASE / "data/rosbags/vla_forward_001_trimmed"
TASK = BASE / "data/vla_tasks/vla_forward_001_trimmed.json"
OUT = BASE / "data/vla_dataset/demo_001"

if OUT.exists():
    raise SystemExit("HATA: demo_001 zaten var. Mevcut veriler korunuyor.")

task = json.loads(TASK.read_text(encoding="utf-8"))

reader = SequentialReader()
reader.open(
    StorageOptions(uri=str(BAG), storage_id="mcap"),
    ConverterOptions("cdr", "cdr")
)

topics = {
    "/rescue_ugv/camera": (Image, []),
    "/rescue_ugv/scan": (LaserScan, []),
    "/model/rescue_ugv/odometry": (Odometry, []),
    "/rescue_ugv/cmd_vel_request": (Twist, []),
    "/model/rescue_ugv/cmd_vel": (Twist, []),
}

print("Kisa rosbag okunuyor...")

while reader.has_next():
    topic, raw, timestamp = reader.read_next()

    if topic in topics:
        cls, records = topics[topic]
        records.append((timestamp, deserialize_message(raw, cls)))

def get_series(name):
    result = sorted(topics[name][1], key=lambda item: item[0])
    return ([item[0] for item in result], result)

camera_times, cameras = get_series("/rescue_ugv/camera")
scan_times, scans = get_series("/rescue_ugv/scan")
odom_times, odoms = get_series("/model/rescue_ugv/odometry")
req_times, requests = get_series("/rescue_ugv/cmd_vel_request")
act_times, actions = get_series("/model/rescue_ugv/cmd_vel")

def previous(times, records, timestamp, max_age_s):
    idx = bisect.bisect_right(times, timestamp) - 1

    if idx < 0:
        return None

    item = records[idx]
    age = (timestamp - item[0]) / 1e9

    if age < 0 or age > max_age_s:
        return None

    return item[1], round(age, 4)

def front_lidar(scan):
    values = []

    for i, distance in enumerate(scan.ranges):
        angle = scan.angle_min + i * scan.angle_increment

        if abs(angle) > math.radians(10):
            continue

        if (math.isfinite(distance)
                and scan.range_min <= distance <= scan.range_max):
            values.append(float(distance))

    return round(min(values), 4) if values else None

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
        raise ValueError(f"Desteklenmeyen encoding: {encoding}")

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
        frame = cv2.cvtColor(frame, conversions[encoding])

    return frame

OUT.mkdir(parents=True)
(OUT / "images").mkdir()

samples = []
last_camera_ns = None
start_ns = cameras[0][0]

for timestamp, camera in cameras:
    if last_camera_ns is not None:
        if timestamp - last_camera_ns < 150_000_000:
            continue

    last_camera_ns = timestamp

    lidar = previous(scan_times, scans, timestamp, 0.25)
    odom = previous(odom_times, odoms, timestamp, 0.10)
    action = previous(act_times, actions, timestamp, 0.15)
    request = previous(req_times, requests, timestamp, 0.25)

    if lidar is None or odom is None or action is None:
        continue

    scan_msg, scan_age = lidar
    odom_msg, odom_age = odom
    action_msg, action_age = action

    if request:
        request_msg, request_age = request
        requested_linear = float(request_msg.linear.x)
        requested_angular = float(request_msg.angular.z)
    else:
        request_age = None
        requested_linear = None
        requested_angular = None

    applied_linear = float(action_msg.linear.x)
    applied_angular = float(action_msg.angular.z)

    if request is None:
        label_type = "watchdog_or_no_fresh_request"
    elif (abs(requested_linear - applied_linear) < 0.001
          and abs(requested_angular - applied_angular) < 0.001):
        label_type = "teacher_request_applied"
    else:
        label_type = "safety_modified_action"

    frame = decode_image(camera)

    filename = f"frame_{len(samples)+1:04d}.jpg"
    dest = OUT / "images" / filename

    if not cv2.imwrite(
        str(dest), frame,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    ):
        raise RuntimeError(f"Goruntu kaydedilemedi: {filename}")

    p = odom_msg.pose.pose.position

    sample = {
        "sample_id": len(samples) + 1,
        "image": "images/" + filename,
        "instruction": task["instruction"],
        "time_from_record_start_s":
            round((timestamp - start_ns) / 1e9, 4),
        "bag_timestamp_ns": timestamp,
        "camera_sim_stamp_ns":
            camera.header.stamp.sec * 1_000_000_000
            + camera.header.stamp.nanosec,
        "requested_action": {
            "linear_x": requested_linear,
            "angular_z": requested_angular,
            "age_s": request_age
        },
        "applied_action": {
            "linear_x": applied_linear,
            "angular_z": applied_angular,
            "age_s": action_age
        },
        "label_type": label_type,
        "lidar": {
            "front_min_m": front_lidar(scan_msg),
            "age_s": scan_age
        },
        "odometry": {
            "x": round(float(p.x), 6),
            "y": round(float(p.y), 6),
            "age_s": odom_age,
            "frame_id": odom_msg.header.frame_id
        }
    }

    samples.append(sample)

jsonl_path = OUT / "samples.jsonl"

with jsonl_path.open("w", encoding="utf-8") as f:
    for sample in samples:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")

summary = {
    "demo_id": "demo_001",
    "source_bag": str(BAG),
    "instruction": task["instruction"],
    "sample_count": len(samples),
    "teacher_request_applied": sum(
        s["label_type"] == "teacher_request_applied"
        for s in samples
    ),
    "safety_modified_action": sum(
        s["label_type"] == "safety_modified_action"
        for s in samples
    ),
    "no_fresh_request": sum(
        s["label_type"] == "watchdog_or_no_fresh_request"
        for s in samples
    ),
    "nonzero_applied_action": sum(
        abs(s["applied_action"]["linear_x"]) > 0.0001
        or abs(s["applied_action"]["angular_z"]) > 0.0001
        for s in samples
    ),
    "synchronization": "causal_previous_bag_receive_timestamp",
    "status": "demonstration_samples_not_trained_vla"
}

(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n=== VLA DEMO 001 ORNEKLERI ===")
print("Toplam eslestirilmis ornek:", len(samples))
print("Ogretici istegi uygulanan:", summary["teacher_request_applied"])
print("Guvenlik tarafindan degistirilen:", summary["safety_modified_action"])
print("Taze hareket istegi olmayan:", summary["no_fresh_request"])
print("Sifirdan farkli uygulanan eylem:", summary["nonzero_applied_action"])
print("Kayit klasoru:", OUT)
print("Orijinal rosbag korunuyor.")
print("Robota hareket komutu gonderilmedi.")
