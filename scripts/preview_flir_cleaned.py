from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from PIL import Image, ImageOps, ImageDraw

ZIP = Path("/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip")
OUT = Path.home() / "rescue_ugv/runs/flir_cleaned_audit/preview_person_train_val.jpg"
ROOT = "FLIR_YOLO_Dataset"

if OUT.exists():
    raise SystemExit("Onizleme zaten mevcut, dosya korunuyor.")

samples = {"train": [], "val": []}
videos = {"train": set(), "val": set()}

with ZipFile(ZIP) as z:
    names = set(z.namelist())

    for name in z.namelist():
        parts = name.split("/")

        if len(parts) != 4 or parts[1] != "images":
            continue

        split = parts[2]

        if split not in samples or len(samples[split]) >= 3:
            continue

        if not name.lower().endswith(".jpg"):
            continue

        stem = Path(name).stem
        video = stem.split("-frame-")[0]

        if video in videos[split]:
            continue

        label_name = f"{ROOT}/labels/{split}/{stem}.txt"

        if label_name not in names:
            continue

        boxes = []

        for line in z.read(label_name).decode("utf-8").splitlines():
            p = line.split()

            if len(p) == 5 and p[0] == "0":
                boxes.append(list(map(float, p[1:])))

        if not boxes:
            continue

        with Image.open(BytesIO(z.read(name))) as img:
            original = img.convert("RGB")
            thumb = ImageOps.contain(original, (480, 275))

        tile = Image.new("RGB", (500, 330), "white")

        left = (500 - thumb.width) // 2
        top = 10 + (275 - thumb.height) // 2

        tile.paste(thumb, (left, top))
        draw = ImageDraw.Draw(tile)

        for x, y, w, h in boxes:
            x1 = left + (x - w / 2) * thumb.width
            y1 = top + (y - h / 2) * thumb.height
            x2 = left + (x + w / 2) * thumb.width
            y2 = top + (y + h / 2) * thumb.height

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="lime",
                width=3
            )

        draw.text((10, 292), f"{split.upper()} | person: {len(boxes)}", fill="black")
        draw.text((10, 310), video[:62], fill="black")

        samples[split].append(tile)
        videos[split].add(video)

    if any(len(samples[s]) != 3 for s in samples):
        raise SystemExit("Yeterli farkli videodan insan goruntusu bulunamadi.")

    sheet = Image.new("RGB", (1500, 660), "#dddddd")

    for row, split in enumerate(("train", "val")):
        for col, tile in enumerate(samples[split]):
            sheet.paste(tile, (col * 500, row * 330))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT, quality=92)

print("=== FLIR GORSEL KONTROL ===")
print("Train: 3 farkli videodan goruntu")
print("Val: 3 farkli videodan goruntu")
print("Yesil kutular: person etiketleri")
print("Onizleme:", OUT)
print("Veri seti degistirilmedi.")
print("Model egitilmedi.")
print("KONTROL TAMAMLANDI")
