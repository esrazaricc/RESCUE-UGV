import csv
from collections import Counter
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"

SIM = ROOT / "data/sim_dataset"
RECON = ROOT / "data/recon"
OUTPUT_DIR = ROOT / "data/integrated"
OUTPUT = OUTPUT_DIR / "dataset_registry.csv"


def read_csv(path):
    if not path.is_file():
        raise SystemExit(f"DOSYA BULUNAMADI: {path}")

    with path.open(
        newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


FIELDS = [
    "sample_id",
    "source",
    "task",
    "image_path",
    "goal_image_path",
    "victim_visible",
    "label_status",
    "split",
    "episode_id",
    "current_step",
    "goal_step",
    "horizon",
    "action_0",
    "action_1",
    "delta_yaw",
]

# 1. Gazebo verileri
label_rows = read_csv(SIM / "labels.csv")

labels = {}
for row in label_rows:
    name = row["filename"]

    if name in labels:
        raise SystemExit(f"Tekrarlanan etiket: {name}")

    if row["victim_visible"] not in ("0", "1"):
        raise SystemExit(f"Gecersiz etiket: {name}")

    labels[name] = row["victim_visible"]

images = sorted(
    (SIM / "images").glob("frame_*.png")
)

image_names = {p.name for p in images}

missing = set(labels) - image_names
if missing:
    raise SystemExit(
        "Etiketi bulunan ama goruntusu olmayan dosyalar: "
        + str(sorted(missing))
    )

records = []

for path in images:
    label = labels.get(path.name, "")

    records.append({
        "sample_id": "gazebo:" + path.name,
        "source": "gazebo",
        "task": "victim_presence",
        "image_path": str(path),
        "goal_image_path": "",
        "victim_visible": label,
        "label_status": "verified" if label else "pending",
        "split": "unassigned",
    })

# 2. Berkeley RECON navigasyon verileri
recon_pairs = read_csv(
    RECON / "dataset_split.csv"
)

recon_frames = read_csv(
    RECON / "multi_episode_manifest.csv"
)

for i, row in enumerate(recon_pairs, start=1):
    records.append({
        "sample_id": f"recon:{i:05d}",
        "source": "berkeley_recon",
        "task": "goal_conditioned_navigation",
        "image_path": row["current_image"],
        "goal_image_path": row["goal_image"],
        "victim_visible": "",
        "label_status": "source_annotation",
        "split": row["split"],
        "episode_id": row["episode_id"],
        "current_step": row["current_step"],
        "goal_step": row["goal_step"],
        "horizon": row["horizon"],
        "action_0": row["action_0"],
        "action_1": row["action_1"],
        "delta_yaw": row["delta_yaw"],
    })

# 3. Ortak katalog
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    raise SystemExit(
        "Katalog zaten mevcut; uzerine yazilmadi: "
        + str(OUTPUT)
    )

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=FIELDS
    )
    writer.writeheader()
    writer.writerows(records)

# 4. Rapor
print("\nRESCUE-UGV INTEGRATED DATASET")
print("=" * 40)

print("Gazebo goruntuleri:", len(images))
print("Gazebo etiketli:", len(labels))
print("Gazebo etiket bekleyen:", len(images) - len(labels))

print("RECON kaynak goruntuleri:", len(recon_frames))
print("RECON navigasyon ciftleri:", len(recon_pairs))

print("\nRECON veri ayrimi:")
splits = Counter(r["split"] for r in recon_pairs)
for name, count in sorted(splits.items()):
    print(f"  {name}: {count}")

print("\nKATALOG KAYDI:", len(records))
print("DOSYA:", OUTPUT)
print("ENTEGRASYON KATALOGU HAZIR")
