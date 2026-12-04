import json
from collections import Counter
from pathlib import Path

from geometry_msgs.msg import Twist
from rclpy.serialization import deserialize_message
from rosbag2_py import (
    SequentialReader,
    SequentialWriter,
    StorageOptions,
    ConverterOptions,
    TopicMetadata,
)

BASE = Path.home() / "rescue_ugv"
SOURCE = BASE / "data/rosbags/vla_forward_001"
TARGET = BASE / "data/rosbags/vla_forward_001_trimmed"

TASK_SOURCE = BASE / "data/vla_tasks/vla_forward_001.json"
TASK_TARGET = BASE / "data/vla_tasks/vla_forward_001_trimmed.json"

REQUEST_TOPIC = "/rescue_ugv/cmd_vel_request"

if TARGET.exists() or TASK_TARGET.exists():
    raise SystemExit(
        "HATA: Hedef kayit zaten var. Mevcut dosyalar korunuyor."
    )

def open_reader():
    reader = SequentialReader()
    reader.open(
        StorageOptions(
            uri=str(SOURCE),
            storage_id="mcap"
        ),
        ConverterOptions("cdr", "cdr")
    )
    return reader

# 1. Ilk ileri hareket istegini bul.
reader = open_reader()
topics = reader.get_all_topics_and_types()

first_move_ns = None

while reader.has_next():
    topic, raw, timestamp = reader.read_next()

    if topic != REQUEST_TOPIC:
        continue

    msg = deserialize_message(raw, Twist)

    if msg.linear.x > 0.0001:
        first_move_ns = timestamp
        break

del reader

if first_move_ns is None:
    raise SystemExit("HATA: Ileri hareket istegi bulunamadi.")

start_ns = first_move_ns - 500_000_000
end_ns = first_move_ns + 3_500_000_000

print("Hareket baslangici bulundu.")
print("Kesilecek kayit araligi: -0.5 / +3.5 saniye")

# 2. Yeni MCAP dosyasini olustur.
reader = open_reader()

writer = SequentialWriter()
writer.open(
    StorageOptions(
        uri=str(TARGET),
        storage_id="mcap"
    ),
    ConverterOptions("cdr", "cdr")
)

for topic in topics:
    writer.create_topic(
        TopicMetadata(
            id=0,
            name=topic.name,
            type=topic.type,
            serialization_format=topic.serialization_format
        )
    )

counts = Counter()

while reader.has_next():
    topic, raw, timestamp = reader.read_next()

    if timestamp < start_ns:
        continue

    if timestamp > end_ns:
        break

    writer.write(topic, raw, timestamp)
    counts[topic] += 1

del writer
del reader

# 3. Turkce gorev aciklamasini koru.
task = json.loads(TASK_SOURCE.read_text(encoding="utf-8"))

task["source_rosbag"] = str(SOURCE)
task["rosbag"] = str(TARGET)
task["window_start_ns"] = start_ns
task["window_end_ns"] = end_ns
task["window_relative_to_first_forward_request_s"] = [
    -0.5, 3.5
]
task["note"] = (
    "Bu kayit bir hareket gosterimidir. "
    "Kamera kareleri ve eylemler henuz tek tek eslestirilmedi."
)

TASK_TARGET.write_text(
    json.dumps(task, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n=== VLA DEMO 001 KISA KAYIT ===")

for topic, count in sorted(counts.items()):
    print(topic, ":", count)

print("\nYeni rosbag:", TARGET)
print("Gorev bilgisi:", TASK_TARGET)
print("Orijinal 1.6 GiB kayit korunuyor.")
print("Robot hareket ettirilmedi.")
