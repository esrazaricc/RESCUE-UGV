import html
import re
import zipfile
from pathlib import Path, PurePosixPath

ZIP = Path(
    "/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip"
)

OUT = Path.home() / "rescue_ugv/data/flir_preview_001"

if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit("Onizleme klasoru zaten dolu. Dosyalar korundu.")

OUT.mkdir(parents=True, exist_ok=True)

samples = []

with zipfile.ZipFile(ZIP) as z:
    names = set(z.namelist())

    images = sorted(
        n for n in names
        if "/images/" in n
        and n.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    used_videos = set()

    for split in ("train", "val"):
        positives = 0
        negatives = 0

        for image in images:
            if f"/images/{split}/" not in image:
                continue

            label = str(
                PurePosixPath(
                    image.replace("/images/", "/labels/", 1)
                ).with_suffix(".txt")
            )

            if label not in names:
                continue

            lines = z.read(label).decode(
                "utf-8-sig", errors="replace"
            ).splitlines()

            boxes = []

            for line in lines:
                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                if parts[0] == "0":
                    try:
                        boxes.append(tuple(map(float, parts[1:])))
                    except ValueError:
                        continue

            match = re.search(
                r"(video-.+?)-frame-",
                PurePosixPath(image).name
            )

            video = match.group(1) if match else image

            if video in used_videos:
                continue

            want_positive = bool(boxes)

            if want_positive and positives >= 2:
                continue

            if not want_positive and negatives >= 1:
                continue

            if want_positive and len(boxes) > 8:
                continue

            number = len(samples) + 1
            extension = PurePosixPath(image).suffix.lower()
            filename = f"sample_{number:02d}{extension}"

            (OUT / filename).write_bytes(z.read(image))

            samples.append({
                "filename": filename,
                "split": split,
                "person_count": len(boxes),
                "boxes": boxes,
                "source": PurePosixPath(image).name
            })

            used_videos.add(video)

            if want_positive:
                positives += 1
            else:
                negatives += 1

            if positives == 2 and negatives == 1:
                break

cards = []

for sample in samples:
    boxes_html = []

    for x, y, w, h in sample["boxes"]:
        left = (x - w / 2) * 100
        top = (y - h / 2) * 100

        boxes_html.append(
            '<div class="bbox" style="'
            f'left:{left:.4f}%;'
            f'top:{top:.4f}%;'
            f'width:{w*100:.4f}%;'
            f'height:{h*100:.4f}%;'
            '"></div>'
        )

    cards.append(
        '<article>'
        '<div class="photo">'
        f'<img src="{html.escape(sample["filename"])}">'
        + "".join(boxes_html)
        + '</div>'
        f'<h3>{html.escape(sample["filename"])}</h3>'
        f'<p>Bolum: {html.escape(sample["split"])}</p>'
        f'<p>Person kutusu: {sample["person_count"]}</p>'
        f'<small>{html.escape(sample["source"])}</small>'
        '</article>'
    )

page = """
<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>FLIR Etiket Kontrolu</title>
<style>
body { font-family: Arial; background:#eee; padding:24px; }
main { display:grid; grid-template-columns:repeat(2,1fr); gap:20px; }
article { background:white; padding:14px; border-radius:10px; }
.photo { position:relative; width:100%; line-height:0; }
.photo img { display:block; width:100%; }
.bbox {
  position:absolute;
  border:3px solid red;
  box-sizing:border-box;
}
small { overflow-wrap:anywhere; }
@media(max-width:750px) {
  main { grid-template-columns:1fr; }
}
</style>
</head>
<body>
<h1>FLIR YOLO - Etiket Kontrolu</h1>
<p>Kirmizi kutular: person (sinif 0)</p>
<main>
""" + "\n".join(cards) + """
</main>
</body>
</html>
"""

(OUT / "preview.html").write_text(page, encoding="utf-8")

print("\nFLIR ONIZLEME HAZIR")
print("Ornek goruntu:", len(samples))
print("Klasor:", OUT)
print("HTML:", OUT / "preview.html")
print("ZIP dosyasi degistirilmedi.")
