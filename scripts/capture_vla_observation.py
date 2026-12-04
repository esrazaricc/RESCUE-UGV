from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

OUT = Path.home() / "rescue_ugv/data/vla_observations"
FILE = OUT / "camera_001.png"

if FILE.exists():
    raise SystemExit(
        "camera_001.png zaten var. Eski kayit korunuyor."
    )

OUT.mkdir(parents=True, exist_ok=True)


class CameraCapture(Node):
    def __init__(self):
        super().__init__("vla_camera_capture")
        self.finished = False
        self.saved = False

        self.create_subscription(
            Image,
            "/rescue_ugv/camera",
            self.callback,
            qos_profile_sensor_data
        )

        print("Gazebo kamera goruntusu bekleniyor...")

    def callback(self, msg):
        if self.finished:
            return

        encoding = msg.encoding.lower()
        channels = {
            "rgb8": 3,
            "bgr8": 3,
            "rgba8": 4,
            "bgra8": 4,
            "mono8": 1,
        }

        if encoding not in channels:
            print("Desteklenmeyen goruntu tipi:", encoding)
            self.finished = True
            return

        n = channels[encoding]

        raw = np.frombuffer(msg.data, dtype=np.uint8)
        rows = raw.reshape(msg.height, msg.step)

        pixels = rows[:, :msg.width * n].copy()

        if n == 1:
            frame = pixels
        else:
            frame = pixels.reshape(msg.height, msg.width, n)

        if encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif encoding == "rgba8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        elif encoding == "bgra8":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        self.saved = cv2.imwrite(str(FILE), frame)
        self.finished = True

        print("\n=== VLA GOZLEM KAYDI ===")
        print("Kaydedildi:", self.saved)
        print("Boyut:", msg.width, "x", msg.height)
        print("Encoding:", encoding)
        print("Simulasyon zamani:",
              msg.header.stamp.sec,
              msg.header.stamp.nanosec)
        print("Dosya:", FILE)


rclpy.init()
node = CameraCapture()

start = time.monotonic()

try:
    while rclpy.ok() and not node.finished:
        if time.monotonic() - start > 15:
            print("HATA: 15 saniyede kamera verisi gelmedi.")
            break

        rclpy.spin_once(node, timeout_sec=1.0)
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
