import json
from pathlib import Path

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_004"

SOURCE = ROOT / "samples.jsonl"
OUTPUT = ROOT / "reviewed_candidates.jsonl"
SUMMARY = ROOT / "review_summary.json"

RIGHT_IDS = set(range(4, 15))
STOP_IDS = set(range(15, 20)) | set(range(24, 28))
SELECTED = RIGHT_IDS | STOP_IDS

if OUTPUT.exists() or SUMMARY.exists():
    raise SystemExit(
        "HATA: Secim dosyalari zaten mevcut. "
        "Eski veriler korunuyor."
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
found = set()

for sample in samples:
    sid = sample["sample_id"]

    if sid not in SELECTED:
        excluded.append(sid)
        continue

    found.add(sid)

    if not sample["training_candidate"]:
        raise RuntimeError(
            f"Ornek {sid}: zaman eslesmesi uygun degil."
        )

    if not (ROOT / sample["image"]).is_file():
        raise RuntimeError(
            f"Ornek {sid}: goruntu eksik."
        )

    linear = sample["applied_action"]["linear_x"]
    angular = sample["applied_action"]["angular_z"]

    if sid in RIGHT_IDS:
        if abs(linear) > 0.001 or angular >= -0.001:
            raise RuntimeError(
                f"Ornek {sid}: saga donus etiketi hatali."
            )
        phase = "turning_right"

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

if found != SELECTED:
    raise RuntimeError(
        f"Eksik ornekler: {sorted(SELECTED - found)}"
    )

with OUTPUT.open("w", encoding="utf-8") as f:
    for item in selected:
        f.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

summary = {
    "demo": "vla_right_004_retry",
    "total_samples": len(samples),
    "selected_total": len(selected),
    "right_turn_candidates": len(RIGHT_IDS),
    "stop_candidates": len(STOP_IDS),
    "excluded_ids": excluded,
    "final_training_approved": False
}

SUMMARY.write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== VLA DEMO 004 SECIM SONUCU ===")
print("Toplam ornek:", len(samples))
print("Secilen toplam:", len(selected))
print("Saga donus adaylari:", len(RIGHT_IDS))
print("Durma adaylari:", len(STOP_IDS))
print("Haric tutulan:", excluded)
print("Nihai egitim onayi: HAYIR")
print("Dosya:", OUTPUT)
print("Orijinal veriler korundu.")
print("Robot hareket ettirilmedi.")
