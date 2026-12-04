import json
from pathlib import Path

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_002"

SOURCE = ROOT / "samples.jsonl"
OUTPUT = ROOT / "reviewed_candidates.jsonl"
SUMMARY = ROOT / "review_summary.json"

TURN_IDS = {3, 4, 5, 6}
STOP_IDS = {7, 8, 9, 10, 14, 15, 16}
SELECTED = TURN_IDS | STOP_IDS

if OUTPUT.exists() or SUMMARY.exists():
    raise SystemExit(
        "HATA: Secim dosyalari zaten mevcut. "
        "Var olan veriler korunuyor."
    )

samples = [
    json.loads(line)
    for line in SOURCE.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

selected = []
excluded = []
found_ids = set()

for sample in samples:
    sid = sample["sample_id"]

    if sid not in SELECTED:
        excluded.append(sid)
        continue

    found_ids.add(sid)

    if not sample["training_candidate"]:
        raise RuntimeError(
            f"Ornek {sid}: zaman eslesmesi uygun degil."
        )

    image = ROOT / sample["image"]

    if not image.is_file():
        raise RuntimeError(
            f"Ornek {sid}: kamera goruntusu eksik."
        )

    action = sample["applied_action"]
    linear = action["linear_x"]
    angular = action["angular_z"]

    if sid in TURN_IDS:
        if abs(linear) > 0.001 or angular <= 0.001:
            raise RuntimeError(
                f"Ornek {sid}: sola donus etiketi hatali."
            )
        phase = "turning"

    else:
        if abs(linear) > 0.001 or abs(angular) > 0.001:
            raise RuntimeError(
                f"Ornek {sid}: durma etiketi hatali."
            )
        phase = "stopped"

    item = dict(sample)

    item["task_phase_hint"] = phase
    item["review_status"] = "preliminary_candidate"
    item["final_training_approved"] = False

    selected.append(item)

missing = SELECTED - found_ids

if missing:
    raise RuntimeError(
        f"Eksik ornek ID: {sorted(missing)}"
    )

with OUTPUT.open("w", encoding="utf-8") as f:
    for item in selected:
        f.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

summary = {
    "demo": "vla_left_002",
    "total_samples": len(samples),
    "selected_total": len(selected),
    "turn_candidates": len(TURN_IDS),
    "stop_candidates": len(STOP_IDS),
    "excluded_ids": excluded,
    "final_training_approved": False,
    "note": (
        "Gorsel ve zamansal on secim. "
        "Gorev asamasi ve etiket tutarliligi "
        "egitimden once ayrica dogrulanmali."
    )
}

SUMMARY.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== VLA DEMO 002 SECIM SONUCU ===")
print("Toplam ornek:", len(samples))
print("Secilen toplam:", len(selected))
print("Sola donus adayi:", len(TURN_IDS))
print("Durma adayi:", len(STOP_IDS))
print("Disarida birakilan:", excluded)
print("Dosya:", OUTPUT)
print("Orijinal veriler korundu.")
print("Robot hareket ettirilmedi.")
