import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_004"

samples = [
    json.loads(line)
    for line in (ROOT / "samples.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

COLS = 4
PER_PAGE = 16

TILE_W = 340
TILE_H = 295

pages = math.ceil(len(samples) / PER_PAGE)

for page in range(pages):
    batch = samples[
        page * PER_PAGE:(page + 1) * PER_PAGE
    ]

    rows = math.ceil(len(batch) / COLS)

    canvas = np.full(
        (rows * TILE_H, COLS * TILE_W, 3),
        235,
        dtype=np.uint8
    )

    for i, sample in enumerate(batch):
        frame = cv2.imread(
            str(ROOT / sample["image"])
        )

        if frame is None:
            raise RuntimeError(
                f'Goruntu bulunamadi: {sample["image"]}'
            )

        frame = cv2.resize(frame, (320, 240))

        linear = sample["applied_action"]["linear_x"]
        angular = sample["applied_action"]["angular_z"]

        if angular < -0.001 and abs(linear) < 0.001:
            movement = "SAGA DON"
        elif angular > 0.001 and abs(linear) < 0.001:
            movement = "SOLA DON"
        elif linear > 0.001 and abs(angular) < 0.001:
            movement = "ILERI"
        elif abs(linear) < 0.001 and abs(angular) < 0.001:
            movement = "DUR"
        else:
            movement = "DIGER"

        candidate = sample["training_candidate"]
        status = "ADAY" if candidate else "INCELE"

        color = (
            (35, 145, 35)
            if candidate else (0, 150, 220)
        )

        row = i // COLS
        col = i % COLS

        x = col * TILE_W
        y = row * TILE_H

        canvas[
            y + 30:y + 270,
            x + 10:x + 330
        ] = frame

        title = (
            f'#{sample["sample_id"]:02d} '
            f'{movement} '
            f'{sample["time_from_start_s"]:.2f}s'
        )

        cv2.putText(
            canvas, title,
            (x + 10, y + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52, color, 2
        )

        cv2.putText(
            canvas,
            f'{status}  angular={angular:+.3f}',
            (x + 10, y + 288),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, color, 1
        )

    output = ROOT / f"review_page_{page+1:02d}.jpg"

    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError("Gorsel kaydedilemedi.")

    print(f"Sayfa {page+1}: {output}")

print("\n=== VLA DEMO 004 GORSEL INCELEME ===")
print("Toplam goruntu:", len(samples))
print("Olusturulan sayfa:", pages)
print("Robot hareket ettirilmedi.")
