import csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path.home() / "rescue_ugv"
REGISTRY = ROOT / "data/integrated/dataset_registry.csv"


def resolve_image(raw):
    p = Path(raw).expanduser()

    if p.is_absolute():
        return p if p.is_file() else None

    bases = [
        ROOT,
        ROOT / "data",
        ROOT / "data/recon",
        ROOT / "data/recon/episodes",
        ROOT / "data/sim_dataset",
    ]

    for base in bases:
        candidate = base / p
        if candidate.is_file():
            return candidate

    return None


with REGISTRY.open(
    newline="", encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

print("\nRESCUE-UGV VERI DOGRULAMA")
print("=" * 45)

sources = Counter(r["source"] for r in rows)

for name, count in sources.items():
    print(f"{name}: {count}")

checked = 0
found = 0
missing = []
episodes = defaultdict(set)

for row in rows:
    for field in ["image_path", "goal_image_path"]:
        value = row.get(field, "").strip()

        if not value:
            continue

        checked += 1

        if resolve_image(value):
            found += 1
        else:
            missing.append(
                (row["sample_id"], field, value)
            )

    if row["source"] == "berkeley_recon":
        episode = row.get("episode_id", "")
        split = row.get("split", "")
        episodes[episode].add(split)

print("\nGORUNTU DOSYALARI")
print("Kontrol edilen yol:", checked)
print("Bulunan dosya:", found)
print("Bulunamayan yol:", len(missing))

if missing:
    print("\nEksik gorunen ilk 5 yol:")
    for item in missing[:5]:
        print(item)

leaks = {
    ep: splits
    for ep, splits in episodes.items()
    if len(splits) > 1
}

print("\nRECON EGITIM/TEST KONTROLU")
print("Bolum sayisi:", len(episodes))
print("Birden fazla kumede olan bolum:", len(leaks))

if leaks:
    print("UYARI - Bolum cakismalari:", leaks)
else:
    print("Bolum duzeyinde cakisma yok.")

print("\nGAZEBO ETIKET KONTROLU")

gazebo = [
    r for r in rows
    if r["source"] == "gazebo"
]

labels = Counter(
    r["victim_visible"] for r in gazebo
)

print("Kazazedeli:", labels["1"])
print("Kazazedesiz:", labels["0"])
print("Etiket bekleyen:", labels[""])

print("\nDOGRULAMA TAMAMLANDI")
