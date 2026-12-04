import csv
import math
import struct
import subprocess
import time
import zlib
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

ROOT = Path.home() / "rescue_ugv/data/sim_dataset"
IMG_DIR = ROOT / "images"
MANIFEST = ROOT / "capture_manifest.csv"

ANGLES = [60, 80, 100]


def chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    )


def save_png(msg, path):
    encoding = msg.encoding.lower()

    if encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Desteklenmeyen format: {msg.encoding}")

    raw = bytearray()

    for y in range(msg.height):
        offset = y * msg.step
        row = bytearray(msg.data[offset:offset + msg.width * 3])

        if encoding == "bgr8":
            row[0::3], row[2::3] = row[2::3], row[0::3]

        raw.extend(b"\x00")
        raw.extend(row)

    header = struct.pack(
        ">IIBBBBB", msg.width, msg.height, 8, 2, 0, 0, 0
    )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )

    path.write_bytes(png)


class Collector(Node):
    def __init__(self):
        super().__init__("rescue_dataset_collector")
        self.frame = None
        self.create_subscription(
            Image, "/rescue_ugv/camera",
            self.on_frame, 10
        )

    def on_frame(self, msg):
        self.frame = msg


def move_robot(angle):
    half = math.radians(angle) / 2

    request = (
        'name: "rescue_ugv" '
        'position { x: 6.0 y: 1.0 z: 0.35 } '
        'orientation { x: 0 y: 0 '
        f'z: {math.sin(half):.8f} '
        f'w: {math.cos(half):.8f} }}'
    )

    command = [
        "gz", "service",
        "-s", "/world/rescue_disaster_world/set_pose",
        "--reqtype", "gz.msgs.Pose",
        "--reptype", "gz.msgs.Boolean",
        "--timeout", "5000",
        "--req", request
    ]

    result = subprocess.run(
        command, capture_output=True, text=True, timeout=12
    )

    if result.returncode != 0 or "data: true" not in result.stdout:
        raise RuntimeError(
            "Robot tasinamadi:\n"
            + result.stdout + result.stderr
        )


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [
        (angle, IMG_DIR / f"frame_{number:03d}.png")
        for number, angle in enumerate(ANGLES, start=4)
    ]

    if any(path.exists() for _, path in tasks):
        raise SystemExit(
            "HATA: Hedef goruntulerden biri zaten var. "
            "Uzerine yazilmadi."
        )

    rclpy.init()
    node = Collector()

    try:
        for angle, path in tasks:
            print(f"Robotun bakis acisi: {angle} derece")
            move_robot(angle)

            node.frame = None
            deadline = time.monotonic() + 2.0

            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.2)

            if node.frame is None:
                raise RuntimeError(
                    "Kamera goruntusu gelmedi. "
                    "ROS-Gazebo kamera koprusunu kontrol et."
                )

            save_png(node.frame, path)

            exists = MANIFEST.exists()

            with MANIFEST.open(
                "a", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)

                if not exists:
                    writer.writerow([
                        "filename", "robot_x", "robot_y",
                        "yaw_deg", "label_status"
                    ])

                writer.writerow([
                    path.name, 6.0, 1.0, angle, "pending"
                ])

            print("KAYDEDILDI:", path.name)

        print("OTOMATIK TOPLAMA TAMAMLANDI")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
