import csv
import math
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from collect_auto_frames import save_png

ROOT = Path.home() / "rescue_ugv"

CSV_PATH = ROOT / "data/integrated/gazebo_motion_001_synced.csv"
BAG = ROOT / "data/rosbags/pilot_motion_001"

OUT = ROOT / "data/integrated/motion_frames"
METADATA = OUT / "motion_frames_metadata.csv"

with CSV_PATH.open(newline="", encoding="utf-8") as f:
    rows = [
        row for row in csv.DictReader(f)
        if row["sync_status"] == "matched"
        and row["robot_yaw_deg"]
    ]

if not rows:
    raise SystemExit("HATA: Eslesmis odometri verisi yok.")

# Acilari -180 / +180 gecislerinden etkilenmeden izle.
angles = [float(r["robot_yaw_deg"]) for r in rows]
unwrapped = [angles[0]]

for previous, current in zip(angles, angles[1:]):
    change = (current - previous + 180) % 360 - 180
    unwrapped.append(unwrapped[-1] + change)

low, high = min(unwrapped), max(unwrapped)
span = high - low

print("Olculen aci araligi:", round(span, 2), "derece")

if span < 3:
    raise SystemExit("Yeterli donus cesitliligi bulunamadi.")

# Aci araligini yaklasik 7 esit seviyede ornekle.
selected_indices = set()

for i in range(7):
    target = low + span * i / 6
    index = min(
        range(len(rows)),
        key=lambda j: abs(unwrapped[j] - target)
    )
    selected_indices.add(index)

selected_indices = sorted(selected_indices)

if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(
        "HATA: Cikti klasorunde dosyalar var. "
        "Mevcut dosyalar korunuyor."
    )

OUT.mkdir(parents=True, exist_ok=True)

selected = {}

for number, index in enumerate(selected_indices, start=1):
    row = rows[index]
    key = round(float(row["camera_sim_time_s"]), 6)

    selected[key] = {
        "filename": f"motion_frame_{number:03d}.png",
        "row": row
    }

reader = rosbag2_py.SequentialReader()

reader.open(
    rosbag2_py.StorageOptions(
        uri=str(BAG), storage_id="mcap"
    ),
    rosbag2_py.ConverterOptions("cdr", "cdr")
)

saved = []

while reader.has_next():
    topic, data, _ = reader.read_next()

    if topic != "/rescue_ugv/camera":
        continue

    msg = deserialize_message(data, Image)
    stamp = msg.header.stamp

    camera_time = round(
        stamp.sec + stamp.nanosec / 1e9, 6
    )

    item = selected.pop(camera_time, None)

    if item is None:
        continue

    filename = item["filename"]
    row = item["row"]

    save_png(msg, OUT / filename)

    saved.append({
        "filename": filename,
        "source_frame_id": row["frame_id"],
        "camera_sim_time_s": row["camera_sim_time_s"],
        "robot_x": row["robot_x"],
        "robot_y": row["robot_y"],
        "robot_yaw_deg": row["robot_yaw_deg"],
        "front_hit_m": row["front_hit_m"],
        "scan_diff_ms": row["scan_diff_ms"],
        "odom_diff_ms": row["odom_diff_ms"]
    })

with METADATA.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=[
            "filename", "source_frame_id",
            "camera_sim_time_s",
            "robot_x", "robot_y",
            "robot_yaw_deg", "front_hit_m",
            "scan_diff_ms", "odom_diff_ms"
        ]
    )

    writer.writeheader()
    writer.writerows(saved)

print("\nHAREKET GORUNTULERI HAZIR")
print("Kaydedilen:", len(saved))
print("Bulunamayan secili kare:", len(selected))
print("Klasor:", OUT)
print("Metadata:", METADATA)
