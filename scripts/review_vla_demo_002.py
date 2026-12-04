import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path.home() / "rescue_ugv"
ROOT = BASE / "data/vla_dataset/demo_002"

samples = [
    json.loads(line)
    for line in (ROOT / "samples.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

TILE_W = 340
TILE_H = 300
COLS = 4
ROWS = (len(samples) + COLS - 1) // COLS

canvas = np.full(
    (ROWS * TILE_H, COLS * TILE_W, 3),
    235,
    dtype=np.uint8
)

for i, sample in enumerate(samples):
    image_path = ROOT / sample["image"]
    frame = cv2.imread(str(image_path))

    if frame is None:
        raise RuntimeError(
            f"Goruntu okunamadi: {image_path}"
        )

    frame = cv2.resize(frame, (320, 240))

    angular = sample["applied_action"]["angular_z"]
    linear = sample["applied_action"]["linear_x"]

    if angular > 0.001:
        movement = "SOLA DON"
    elif angular < -0.001:
        movement = "SAGA DON"
    elif linear > 0.001:
        movement = "ILERI"
    else:
        movement = "DUR"

    accepted = sample["training_candidate"]
    status = "ADAY" if accepted else "INCELE"

    color = (
        (40, 150, 40)
        if accepted else (0, 160, 220)
    )

    row = i // COLS
    col = i % COLS

    x = col * TILE_W
    y = row * TILE_H

    canvas[
        y + 35:y + 275,
        x + 10:x + 330
    ] = frame

    label = (
        f'#{sample["sample_id"]:02d} '
        f'{movement} '
        f'{sample["time_from_start_s"]:.2f}s'
    )

    cv2.putText(
        canvas, label,
        (x + 10, y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52, color, 2
    )

    cv2.putText(
        canvas,
        f'{status}  angular={angular:+.3f}',
        (x + 10, y + 292),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, color, 1
    )

output = ROOT / "demo_002_contact_sheet.jpg"

if not cv2.imwrite(str(output), canvas):
    raise RuntimeError("Gorsel kaydedilemedi.")

print("=== GORSEL INCELEME HAZIR ===")
print("Toplam goruntu:", len(samples))
print("Dosya:", output)
print("Robot hareket ettirilmedi.")
