
import struct
import time
import zlib
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


OUTPUT = (
    Path.home()
    / "rescue_ugv/data/sim_dataset/images/frame_001.png"
)


def png_chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    )


class CameraSaver(Node):

    def __init__(self):
        super().__init__("camera_saver")
        self.saved = False

        self.subscription = self.create_subscription(
            Image,
            "/rescue_ugv/camera",
            self.save_image,
            10,
        )

    def save_image(self, msg):
        if self.saved:
            return

        encoding = msg.encoding.lower()

        if encoding not in ("rgb8", "bgr8"):
            print("Desteklenmeyen format:", msg.encoding)
            self.saved = True
            return

        rows = bytearray()

        for y in range(msg.height):
            start = y * msg.step
            row = bytearray(
                msg.data[start:start + msg.width * 3]
            )

            if encoding == "bgr8":
                row[0::3], row[2::3] = (
                    row[2::3], row[0::3]
                )

            rows.extend(b"\x00")
            rows.extend(row)

        header = struct.pack(
            ">IIBBBBB",
            msg.width,
            msg.height,
            8, 2, 0, 0, 0
        )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", header)
            + png_chunk(b"IDAT", zlib.compress(bytes(rows)))
            + png_chunk(b"IEND", b"")
        )

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(png)

        print("GORUNTU KAYDEDILDI")
        print("Cozunurluk:", msg.width, "x", msg.height)
        print("Dosya:", OUTPUT)

        self.saved = True


def main():
    rclpy.init()
    node = CameraSaver()

    deadline = time.monotonic() + 15

    try:
        while not node.saved and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=1.0)

        if not node.saved:
            print("15 saniyede kamera verisi gelmedi.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
