import csv
import hashlib
import math
import subprocess
import time
from pathlib import Path

import rclpy
from collect_auto_frames import Collector, save_png

ROOT = Path.home() / "rescue_ugv/data/sim_dataset"
IMAGES = ROOT / "images"
MANIFEST = ROOT / "batch_013_032_manifest.csv"
GALLERY = ROOT / "batch_013_032_review.html"

# Daha once kullanilan gozlem noktalari
STATIONS = [
    (6.0, 1.0, 0.35, [55, 70, 85, 100, 115]),
    (6.0, 1.5, 0.35, [55, 70, 85, 100, 115]),
    (-3.5, -1.0, 0.45, [-35, -20, -5, 10, 25]),
    (-4.0, 0.0, 0.45, [-25, -10, 5, 20, 35]),
]

TASKS = []
number = 13

for x, y, z, angles in STATIONS:
    for angle in angles:
        TASKS.append(
            (f"frame_{number:03d}.png", x, y, z, angle)
        )
        number += 1


def move_robot(x, y, z, angle):
    half = math.radians(angle) / 2

    request = (
        'name: "rescue_ugv" '
        f'position {{ x: {x} y: {y} z: {z} }} '
        'orientation { x: 0 y: 0 '
        f'z: {math.sin(half):.8f} '
        f'w: {math.cos(half):.8f} }}'
    )

    result = subprocess.run(
        [
            "gz", "service",
            "-s", "/world/rescue_disaster_world/set_pose",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "5000",
            "--req", request
        ],
        capture_output=True,
        text=True,
        timeout=12
    )

    if result.returncode != 0 or "data: true" not in result.stdout:
        raise RuntimeError(
            "Robot konumu degistirilemedi:\n"
            + result.stdout + result.stderr
        )


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)

    # Eski dosyalarin uzerine yazmayalim.
    for filename, *_ in TASKS:
        if (IMAGES / filename).exists():
            raise SystemExit(
                f"HATA: {filename} zaten var. "
                "Mevcut dosyalar korunuyor."
            )

    if MANIFEST.exists():
        raise SystemExit(
            "HATA: Bu partinin manifest dosyasi zaten var."
        )

    rclpy.init()
    node = Collector()
    completed = []
    known_hashes = set()

    try:
        with MANIFEST.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                "filename",
                "requested_x",
                "requested_y",
                "requested_z",
                "requested_yaw_deg",
                "victim_visible",
                "review_status",
                "sha256"
            ])

            for filename, x, y, z, angle in TASKS:
                print(
                    f"\nKONUM X={x}, Y={y}, ACI={angle}",
                    flush=True
                )

                move_robot(x, y, z, angle)

                # Yeni kamera acisina gecis icin bekle.
                settle_until = time.monotonic() + 1.5

                while time.monotonic() < settle_until:
                    rclpy.spin_once(
                        node, timeout_sec=0.2
                    )

                # Yeni konumdan gelen kamerayi bekle.
                node.frame = None
                deadline = time.monotonic() + 5.0

                while (
                    node.frame is None
                    and time.monotonic() < deadline
                ):
                    rclpy.spin_once(
                        node, timeout_sec=0.2
                    )

                if node.frame is None:
                    raise RuntimeError(
                        "Kamera verisi gelmedi. "
                        "Kamera koprusunu kontrol et."
                    )

                path = IMAGES / filename
                save_png(node.frame, path)

                digest = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if digest in known_hashes:
                    print(
                        "UYARI: Ayni PNG verisi tekrarlandi!"
                    )

                known_hashes.add(digest)

                writer.writerow([
                    filename, x, y, z, angle,
                    "", "pending", digest
                ])
                file.flush()

                completed.append(
                    (filename, x, y, angle)
                )

                print("KAYDEDILDI:", filename, flush=True)

    finally:
        node.destroy_node()
        rclpy.shutdown()

        # Kaydedilen goruntulerin inceleme galerisi
        cards = []

        for filename, x, y, angle in completed:
            cards.append(
                '<figure>'
                f'<img src="images/{filename}" width="320">'
                f'<figcaption>{filename} | '
                f'X={x}, Y={y}, {angle} derece'
                '</figcaption>'
                '</figure>'
            )

        html = (
            '<!doctype html><html><head>'
            '<meta charset="utf-8">'
            '<title>Rescue-UGV Kamera Galerisi</title>'
            '<style>'
            'body{font-family:Arial;margin:25px}'
            'main{display:flex;flex-wrap:wrap;gap:15px}'
            'figure{margin:0;padding:10px;border:1px solid #aaa}'
            'img{max-width:100%}'
            'figcaption{margin-top:8px}'
            '</style></head><body>'
            '<h2>Rescue-UGV - Yeni Kamera Goruntuleri</h2>'
            '<main>' + ''.join(cards) + '</main>'
            '</body></html>'
        )

        GALLERY.write_text(html, encoding="utf-8")

    print("\nOTOMATIK TOPLAMA TAMAMLANDI")
    print("Yeni goruntu:", len(completed))
    print("Toplam hedef:", 12 + len(completed))
    print("Galeri:", GALLERY)
    print("Etiket durumu: pending")


if __name__ == "__main__":
    main()
