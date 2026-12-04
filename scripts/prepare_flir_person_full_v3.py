from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import shutil

BASE = Path.home() / "rescue_ugv"
ZIP = Path("/mnt/c/Users/Esra/Downloads/FLIR_YOLO_Dataset.zip")

OUT = BASE / "data/flir_person_full_v3"
TMP = BASE / "data/flir_person_full_v3_staging"

ROOT = "FLIR_YOLO_Dataset/"

if not ZIP.is_file():
    raise SystemExit("HATA: FLIR ZIP bulunamadi.")

if OUT.exists() or TMP.exists():
    raise SystemExit(
        "HATA: Hedef veya gecici klasor zaten mevcut. "
        "Mevcut dosyalar korunuyor."
    )

counts = Counter()

with ZipFile(ZIP) as z:
    names = set(z.namelist())

    images = list(
        info for info in z.infolist()
        if info.filename.startswith(ROOT + "images/")
        and info.filename.lower().endswith(".jpg")
        and len(Path(info.filename).parts) == 4
    )

    images.sort(key=lambda info: info.filename)

    if len(images) != 11886:
        raise SystemExit(
            f"HATA: 11886 yerine {len(images)} goruntu bulundu."
        )

    required = (
        sum(info.file_size for info in images)
        + 512 * 1024 * 1024
    )

    free = shutil.disk_usage(BASE).free

    print("=== FLIR TAM VERI HAZIRLIGI ===")
    print("Goruntu:", len(images))
    print("Bos disk (GB):", round(free / 1024**3, 2))
    print("Gerekli alan (GB):", round(required / 1024**3, 2))

    if free < required:
        raise SystemExit(
            "HATA: Yeterli bos disk alani yok. "
            "Hicbir dosya olusturulmadi."
        )

    for split in ("train", "val"):
        (TMP / "images" / split).mkdir(
            parents=True, exist_ok=False
        )
        (TMP / "labels" / split).mkdir(
            parents=True, exist_ok=False
        )

    for i, info in enumerate(images, 1):
        parts = Path(info.filename).parts
        split = parts[2]
        filename = parts[3]

        if split not in ("train", "val"):
            raise RuntimeError("Beklenmeyen veri ayrimi.")

        stem = Path(filename).stem
        label_name = f"{ROOT}labels/{split}/{stem}.txt"

        if label_name not in names:
            raise RuntimeError(
                f"Eksik etiket: {label_name}"
            )

        output_image = TMP / "images" / split / filename
        output_label = TMP / "labels" / split / f"{stem}.txt"

        if output_image.exists():
            raise RuntimeError("Tekrarlanan goruntu adi.")

        # Goruntuyu ZIP'ten kopyala.
        with z.open(info) as src, output_image.open("wb") as dst:
            shutil.copyfileobj(src, dst)

        raw = z.read(label_name).decode("utf-8")

        person_lines = [
            line.strip()
            for line in raw.splitlines()
            if line.strip() and line.split()[0] == "0"
        ]

        # Insan bulunmayan goruntulerde bos etiket.
        output_label.write_text(
            "\n".join(person_lines)
            + ("\n" if person_lines else ""),
            encoding="utf-8"
        )

        counts[(split, "images")] += 1
        counts[(split, "persons")] += len(person_lines)

        if person_lines:
            counts[(split, "positive")] += 1

        if i % 2000 == 0 or i == len(images):
            print(f"Hazirlanan: {i}/{len(images)}", flush=True)

    if (
        counts["train", "images"] != 10742
        or counts["val", "images"] != 1144
        or counts["train", "persons"] != 50478
        or counts["val", "persons"] != 4470
    ):
        raise RuntimeError(
            "Veri sayilari onceki denetimle uyusmuyor."
        )

    (TMP / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8"
    )

TMP.rename(OUT)

print("\n=== HAZIRLIK BASARILI ===")
print("Train goruntu:", counts["train", "images"])
print("Val goruntu:", counts["val", "images"])
print("Train insan kutusu:", counts["train", "persons"])
print("Val insan kutusu:", counts["val", "persons"])
print("Train insanli goruntu:", counts["train", "positive"])
print("Val insanli goruntu:", counts["val", "positive"])
print("Sinif sayisi: 1 (person)")
print("Veri klasoru:", OUT)
print("YAML:", OUT / "data.yaml")
print("Onceki modeller korundu.")
print("Model henuz egitilmedi.")
