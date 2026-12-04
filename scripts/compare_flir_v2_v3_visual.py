from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

BASE = Path.home() / "rescue_ugv"
VAL = BASE / "data/flir_person_full_v3"
OUT = BASE / "runs/flir/flir_v2_v3_visual_compare"
RESULT = OUT / "comparison.jpg"

if RESULT.exists():
    raise SystemExit("Karsilastirma gorseli zaten mevcut.")

v2 = YOLO(str(
    BASE / "runs/flir/flir_person_pilot_v2/weights/best.pt"
))
v3 = YOLO(str(
    BASE / "runs/flir/flir_person_full_v3/weights/best.pt"
))

groups = defaultdict(list)

for path in sorted((VAL / "images/val").glob("*.jpg")):
    label = VAL / "labels/val" / (path.stem + ".txt")
    content = label.read_text().strip() if label.exists() else ""
    video = path.stem.split("-frame-")[0]
    groups[video].append((path, label, bool(content)))

selected = []
used_videos = set()

# Bes farkli videodan insan iceren goruntuler.
for video, items in sorted(groups.items()):
    positive = [item for item in items if item[2]]
    if positive and len(selected) < 5:
        selected.append(positive[len(positive) // 2])
        used_videos.add(video)

# Bir adet insan bulunmayan goruntu.
for video, items in sorted(groups.items()):
    if video in used_videos:
        continue

    negatives = [item for item in items if not item[2]]
    if negatives:
        selected.append(negatives[len(negatives) // 2])
        break

if len(selected) != 6:
    raise SystemExit("Alti farkli ornek secilemedi.")

def panel(path, label, model=None, title=""):
    with Image.open(path) as im:
        original = im.convert("RGB")

    width, height = original.size
    scaled = ImageOps.contain(original, (430, 285))

    scale_x = scaled.width / width
    scale_y = scaled.height / height

    draw = ImageDraw.Draw(scaled)

    if model is None:
        raw = label.read_text().splitlines()

        boxes = []
        for line in raw:
            values = line.split()
            if len(values) != 5 or values[0] != "0":
                continue

            x, y, w, h = map(float, values[1:])

            boxes.append((
                (x - w/2) * scaled.width,
                (y - h/2) * scaled.height,
                (x + w/2) * scaled.width,
                (y + h/2) * scaled.height
            ))

        color = "lime"
    else:
        result = model.predict(
            source=str(path),
            imgsz=640,
            conf=0.25,
            device=0,
            verbose=False
        )[0]

        boxes = [
            (
                x1 * scale_x,
                y1 * scale_y,
                x2 * scale_x,
                y2 * scale_y
            )
            for x1, y1, x2, y2
            in result.boxes.xyxy.cpu().tolist()
        ]

        color = "red" if title == "V2" else "cyan"

    for box in boxes:
        draw.rectangle(box, outline=color, width=2)

    tile = Image.new("RGB", (450, 330), "white")
    tile.paste(
        scaled,
        ((450 - scaled.width)//2, 28)
    )

    text = ImageDraw.Draw(tile)
    text.text(
        (10, 8),
        f"{title} | Kutu: {len(boxes)}",
        fill="black"
    )
    text.text(
        (10, 315),
        path.stem[:48],
        fill="black"
    )

    return tile

sheet = Image.new(
    "RGB", (1350, len(selected)*330), "#dddddd"
)

for row, (path, label, _) in enumerate(selected):
    for col, (model, title) in enumerate([
        (None, "GERCEK ETIKET"),
        (v2, "V2"),
        (v3, "V3")
    ]):
        tile = panel(path, label, model, title)
        sheet.paste(tile, (col*450, row*330))

    print(f"Karsilastirilan: {row+1}/6", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
sheet.save(RESULT, quality=92)

print("\n=== FLIR GORSEL KARSILASTIRMA ===")
print("Gorsel:", RESULT)
print("Sol: Gercek etiketler")
print("Orta: Pilot V2")
print("Sag: Tam veri V3")
print("Tahmin guven esigi: 0.25")
print("Modeller degistirilmedi.")
print("KONTROL TAMAMLANDI.")
