import re
import zipfile
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict

ZIP = Path("/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip")

if not ZIP.is_file():
    raise SystemExit("FLIR ZIP dosyasi bulunamadi.")

with zipfile.ZipFile(ZIP) as z:
    names = {
        f.filename for f in z.infolist()
        if not f.is_dir()
    }

    images = sorted(
        n for n in names
        if "/images/" in n
        and PurePosixPath(n).suffix.lower()
        in (".jpg", ".jpeg", ".png")
    )

    labels = {
        n for n in names
        if "/labels/" in n and n.endswith(".txt")
    }

    split_counts = Counter()
    class_counts = Counter()
    person_images = Counter()
    empty_labels = 0
    invalid_lines = 0
    missing_labels = 0
    used_labels = set()
    videos = defaultdict(set)

    for image in images:
        parts = PurePosixPath(image).parts

        if "images" not in parts:
            continue

        split = parts[parts.index("images") + 1]
        split_counts[split] += 1

        match = re.search(
            r"(video-.+?)-frame-", PurePosixPath(image).name
        )
        if match:
            videos[split].add(match.group(1))

        label = str(
            PurePosixPath(
                image.replace("/images/", "/labels/", 1)
            ).with_suffix(".txt")
        )

        if label not in labels:
            missing_labels += 1
            continue

        used_labels.add(label)

        with z.open(label) as f:
            lines = f.read().decode(
                "utf-8-sig", errors="replace"
            ).splitlines()

        if not any(line.strip() for line in lines):
            empty_labels += 1

        found_person = False

        for line in lines:
            tokens = line.strip().split()

            if not tokens:
                continue

            try:
                if len(tokens) != 5:
                    raise ValueError()

                cls = int(tokens[0])
                x, y, w, h = map(float, tokens[1:])

                if not (
                    0 <= cls < 80
                    and 0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                    and x - w / 2 >= -0.001
                    and x + w / 2 <= 1.001
                    and y - h / 2 >= -0.001
                    and y + h / 2 <= 1.001
                ):
                    raise ValueError()

                class_counts[cls] += 1

                if cls == 0:
                    found_person = True

            except (ValueError, OverflowError):
                invalid_lines += 1

        if found_person:
            person_images[split] += 1

    print("\n=== FLIR YOLO VERI KALITESI ===")
    print("Toplam goruntu:", len(images))
    print("Toplam etiket dosyasi:", len(labels))

    print("\nVERI AYRIMI:")
    for split, count in sorted(split_counts.items()):
        print(f"  {split}: {count} goruntu")

    print("\nINSAN ALGILAMA:")
    print("Person kutusu (sinif 0):", class_counts[0])
    print("Person iceren goruntu:", sum(person_images.values()))

    for split, count in sorted(person_images.items()):
        print(f"  {split}: {count}")

    print("\nETIKET KONTROLU:")
    print("Bos etiket dosyasi:", empty_labels)
    print("Eksik etiket dosyasi:", missing_labels)
    print("Eslesmeyen TXT:", len(labels - used_labels))
    print("Gecersiz etiket satiri:", invalid_lines)
    print("Kullanilan sinif sayisi:", len(class_counts))

    print("\nEN SIK 10 SINIF (ID, KUTU SAYISI):")
    for cls, count in class_counts.most_common(10):
        print(f"  {cls}: {count}")

    print("\nVIDEO KAYNAGI KONTROLU:")
    for split, ids in sorted(videos.items()):
        print(f"  {split}: {len(ids)} video kimligi")

    overlap = videos["train"] & videos["val"]
    print("Train/val ortak video kimligi:", len(overlap))

    if overlap:
        print("Ornek ortak video:", sorted(overlap)[:5])

print("\nANALIZ TAMAMLANDI")
print("ZIP dosyasi degistirilmedi.")
