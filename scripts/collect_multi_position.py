import csv
import math
import subprocess
import time
from pathlib import Path

import rclpy
from collect_auto_frames import Collector, save_png

ROOT = Path.home() / "rescue_ugv/data/sim_dataset"
IMAGES = ROOT / "images"
MANIFEST = ROOT / "multi_position_manifest.csv"

# Dosya, X, Y, Z, bakis acisi
POSES = [
    ("frame_009.png", 6.0, 1.5, 0.35, 80),
    ("frame_010.png", 6.0, 1.5, 0.35, 100),
    ("frame_011.png", -3.5, -1.0, 0.45, -5),
    ("frame_012.png", -4.0, 0.0, 0.45, 15),
]


def set_robot_pose(x, y, z, yaw):
    half = math.radians(yaw) / 2.0

    request = (
        'name: "rescue_ugv" '
        f'position {{ x: {x} y: {y} z: {z} }} '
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
        "--req", request,
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=12
    )

    if (
        result.returncode != 0
        or "data: true" not in result.stdout
    ):
        raise RuntimeError(
            "Robot konumu degistirilemedi:\n"
            + result.stdout + result.stderr
        )


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)

    for filename, *_ in POSES:
        if (IMAGES / filename).exists():
            raise SystemExit(
                f"HATA: {filename} zaten var. "
                "Mevcut goruntu korunuyor."
            )

    if MANIFEST.exists():
        raise SystemExit(
            "HATA: Manifest zaten var. "
            "Once mevcut kayitlari kontrol et."
        )

    rclpy.init()
    node = Collector()
    completed = []

    try:
        for filename, x, y, z, yaw in POSES:
            print(f"\nKONUM: X={x}, Y={y}, ACI={yaw}")

            set_robot_pose(x, y, z, yaw)

            # Robot ve kamera goruntusu otursun.
            node.frame = None
            deadline = time.monotonic() + 2.0

            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.2)

            if node.frame is None:
                raise RuntimeError(
                    "Kamera verisi gelmedi. "
                    "Kamera koprusunu kontrol et."
                )

            destination = IMAGES / filename
            save_png(node.frame, destination)

            completed.append([
                filename, x, y, z, yaw, "pending"
            ])

            print("KAYDEDILDI:", filename)

    finally:
        if completed:
            with MANIFEST.open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.writer(f)
                writer.writerow([
                    "filename",
                    "requested_x",
                    "requested_y",
                    "requested_z",
                    "requested_yaw_deg",
                    "label_status",
                ])
                writer.writerows(completed)

        node.destroy_node()
        rclpy.shutdown()

    print("\nTOPLAMA TAMAMLANDI")
    print("Yeni goruntu:", len(completed))
    print("Manifest:", MANIFEST)


if __name__ == "__main__":
    main()
