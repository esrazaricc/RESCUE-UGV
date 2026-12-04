from zipfile import ZipFile
from pathlib import Path
from collections import Counter, defaultdict

ZIP = Path("/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip")

if not ZIP.is_file():
    raise SystemExit("HATA: FLIR ZIP bulunamadi.")

ROOT = "FLIR_YOLO_Dataset/"
counts = Counter()
person_images = Counter()
class_counts = Counter()
video_sets = defaultdict(set)
errors = []

with ZipFile(ZIP) as z:
    names = {
        n for n in z.namelist()
        if not n.endswith("/")
    }

    images = sorted(
        n for n in names
        if n.startswith(ROOT + "images/")
        and Path(n).suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    labels = {
        n for n in names
        if n.startswith(ROOT + "labels/")
        and n.endswith(".txt")
    }

    image_keys = {
        str(Path(n).with_suffix("")).replace(
            "/images/", "/labels/", 1
        )
        for n in images
    }

    label_keys = {
        str(Path(n).with_suffix(""))
        for n in labels
    }

    print("=== FLIR TEMIZ VERI DENETIMI ===")
    print("Goruntu:", len(images))
    print("Etiket:", len(labels))
    print("Eslesen:", len(image_keys & label_keys))
    print("Etiketsiz goruntu:", len(image_keys - label_keys))
    print("Goruntusuz etiket:", len(label_keys - image_keys))

    for name in images:
        parts = name.split("/")
        split = parts[2] if len(parts) > 3 else "diger"
        counts[("images", split)] += 1

        stem = Path(name).stem
        if "-frame-" in stem:
            video = stem.split("-frame-")[0]
            video_sets[split].add(video)

    for name in sorted(labels):
        parts = name.split("/")
        split = parts[2] if len(parts) > 3 else "diger"
        counts[("labels", split)] += 1

        has_person = False

        raw = z.read(name).decode(
            "utf-8", errors="replace"
        )

        for line_no, line in enumerate(
            raw.splitlines(), 1
        ):
            if not line.strip():
                continue

            values = line.split()

            try:
                if len(values) != 5:
                    raise ValueError(
                        "5 alan bekleniyordu"
                    )

                cls = int(values[0])
                x, y, w, h = map(
                    float, values[1:]
                )

                if not (
                    0 <= cls < 80
                    and 0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                    and x - w/2 >= -0.005
                    and x + w/2 <= 1.005
                    and y - h/2 >= -0.005
                    and y + h/2 <= 1.005
                ):
                    raise ValueError(
                        "Gecersiz sinif veya kutu"
                    )

                class_counts[(split, cls)] += 1

                if cls == 0:
                    has_person = True

            except (ValueError, OverflowError) as e:
                if len(errors) < 10:
                    errors.append(
                        f"{name}:{line_no}: {e}"
                    )

        if has_person:
            person_images[split] += 1

    print("\n=== EGITIM / DOGRULAMA ===")

    for split in ("train", "val", "test"):
        print(f"\n{split.upper()}")
        print("Goruntu:", counts["images", split])
        print("Etiket:", counts["labels", split])
        print(
            "Insan iceren goruntu:",
            person_images[split]
        )
        print(
            "Insan kutusu:",
            class_counts[split, 0]
        )
        print(
            "Kullanilan sinif sayisi:",
            len([
                1 for (s, c), n in class_counts.items()
                if s == split
            ])
        )
        print(
            "Video kimligi sayisi:",
            len(video_sets[split])
        )

    overlap = (
        video_sets["train"]
        & video_sets["val"]
    )

    print("\n=== VIDEO VERI SIZINTISI KONTROLU ===")
    print(
        "Train-val ortak video kimligi:",
        len(overlap)
    )
    print("Ornekler:", sorted(overlap)[:10])

    print("\n=== EN SIK 15 SINIF ===")
    for (split, cls), amount in class_counts.most_common():
        if split == "train":
            print(
                f"Sinif {cls}: {amount} kutu"
            )
            if sum(
                1 for (s, _) in class_counts
                if s == "train"
                and class_counts[s, _] > amount
            ) >= 14:
                break

    print("\n=== ETIKET HATALARI ===")
    print("Gosterilen hata sayisi:", len(errors))
    for error in errors:
        print(error)

print("\nDosyalar degistirilmedi.")
print("Model egitilmedi.")
print("DENETIM TAMAMLANDI.")
