import random
import re
import zipfile
from collections import defaultdict, Counter
from pathlib import Path, PurePosixPath

ZIP = Path("/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip")
ROOT = Path.home() / "rescue_ugv/data/flir_person_pilot"

LIMITS = {
    "train": 600,
    "val": 120,
}

if not ZIP.is_file():
    raise SystemExit("HATA: FLIR ZIP bulunamadi.")

if ROOT.exists():
    raise SystemExit(
        f"HATA: {ROOT} zaten var. Mevcut veriler korunuyor."
    )

rng = random.Random(42)

with zipfile.ZipFile(ZIP) as z:
    names = set(z.namelist())
    groups = defaultdict(lambda: defaultdict(list))

    for name in names:
        p = PurePosixPath(name)

        if "/images/" not in name:
            continue

        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue

        parts = p.parts
        idx = parts.index("images")

        if idx + 1 >= len(parts):
            continue

        split = parts[idx + 1]

        if split not in LIMITS:
            continue

        match = re.search(r"(video-.+?)-frame-", p.name)
        video = match.group(1) if match else p.name

        groups[split][video].append(name)

    ROOT.mkdir(parents=True)

    for split, limit in LIMITS.items():
        image_dir = ROOT / "images" / split
        label_dir = ROOT / "labels" / split

        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        video_groups = []

        for video in sorted(groups[split]):
            frames = sorted(groups[split][video])
            rng.shuffle(frames)
            video_groups.append(frames)

        chosen = []

        # Videolar arasinda dengeli ornekleme
        while len(chosen) < limit:
            progress = False

            for frames in video_groups:
                if frames and len(chosen) < limit:
                    chosen.append(frames.pop())
                    progress = True

            if not progress:
                break

        stats = Counter()

        for image in chosen:
            p = PurePosixPath(image)

            label = str(
                PurePosixPath(
                    image.replace("/images/", "/labels/", 1)
                ).with_suffix(".txt")
            )

            if label not in names:
                raise RuntimeError(f"Etiket eksik: {image}")

            lines = z.read(label).decode(
                "utf-8-sig", errors="replace"
            ).splitlines()

            person_lines = [
                line.strip()
                for line in lines
                if line.strip()
                and line.split()[0] == "0"
            ]

            dest_image = image_dir / p.name
            dest_label = label_dir / (p.stem + ".txt")

            if dest_image.exists() or dest_label.exists():
                raise RuntimeError(f"Tekrar eden dosya: {p.name}")

            dest_image.write_bytes(z.read(image))

            dest_label.write_text(
                "\n".join(person_lines)
                + ("\n" if person_lines else ""),
                encoding="utf-8"
            )

            stats["images"] += 1
            stats["person_boxes"] += len(person_lines)

            if person_lines:
                stats["positive"] += 1
            else:
                stats["negative"] += 1

        print(f"\n=== {split.upper()} ===")
        print("Goruntu:", stats["images"])
        print("Insan iceren goruntu:", stats["positive"])
        print("Insan etiketi olmayan:", stats["negative"])
        print("Toplam person kutusu:", stats["person_boxes"])

yaml_text = (
    f"path: {ROOT}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: person\n"
)

(ROOT / "data.yaml").write_text(
    yaml_text, encoding="utf-8"
)

print("\nFLIR PERSON PILOT HAZIR")
print("Klasor:", ROOT)
print("YOLO YAML:", ROOT / "data.yaml")
print("Orijinal ZIP degistirilmedi.")
