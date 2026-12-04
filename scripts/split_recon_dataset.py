
import csv
import random
from pathlib import Path
from collections import Counter

BASE = Path.home() / "rescue_ugv/data/recon"

SOURCE = BASE / "multi_episode_goal_pairs.csv"
OUTPUT = BASE / "dataset_split.csv"

with SOURCE.open(newline="") as f:
    rows = list(csv.DictReader(f))

episodes = sorted(set(r["episode_id"] for r in rows))

if len(episodes) != 10:
    raise RuntimeError(
        f"10 episode bekleniyordu, {len(episodes)} bulundu."
    )

# Tekrarlanabilir bolme
rng = random.Random(42)
rng.shuffle(episodes)

train_ids = set(episodes[:6])
val_ids = set(episodes[6:8])
test_ids = set(episodes[8:])

for row in rows:
    episode = row["episode_id"]

    if episode in train_ids:
        row["split"] = "train"
    elif episode in val_ids:
        row["split"] = "val"
    else:
        row["split"] = "test"

# Veri sizintisi kontrolu
assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)

columns = list(rows[0].keys())

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

counts = Counter(r["split"] for r in rows)

print("RECON DATASET SPLIT")
print("-" * 45)

print("Train episode:", len(train_ids))
print("Validation episode:", len(val_ids))
print("Test episode:", len(test_ids))

print("\nOrnek sayilari:")
for split in ("train", "val", "test"):
    print(split, counts[split])

print("\nToplam:", len(rows))
print("CSV:", OUTPUT)

print(
    "\nNOT: Bu ayrim ilk pilot deney icindir. "
    "Daha fazla bagimsiz episode gereklidir."
)
