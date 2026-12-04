import json
from pathlib import Path

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_003"

SOURCE = ROOT / "samples.jsonl"
OUTPUT = ROOT / "reviewed_candidates.jsonl"
SUMMARY = ROOT / "review_summary.json"

FORWARD_IDS = set(range(5, 30))
STOP_IDS = set(range(30, 35)) | set(range(39, 43))
SELECTED = FORWARD_IDS | STOP_IDS

if OUTPUT.exists() or SUMMARY.exists():
    raise SystemExit(
        "HATA: Secim dosyalari mevcut. "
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

    if sid in FORWARD_IDS:
        if linear <= 0.001 or abs(angular) > 0.001:
            raise RuntimeError(
                f"Ornek {sid}: ileri hareket etiketi hatali."
            )
        phase = "moving_forward"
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
    "demo": "vla_forward_003",
    "total_samples": len(samples),
    "selected_total": len(selected),
    "forward_candidates": len(FORWARD_IDS),
    "stop_candidates": len(STOP_IDS),
    "excluded_ids": excluded,
    "final_training_approved": False,
    "note": (
        "Gorsel ve zamansal on secim. "
        "Durma kararinin ogrenilmesi icin "
        "gorev ilerleme bilgisi gerekliligi "
        "ayrica degerlendirilecek."
    )
}

SUMMARY.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n=== VLA DEMO 003 SECIM SONUCU ===")
print("Toplam ornek:", len(samples))
print("Secilen toplam:", len(selected))
print("Ileri hareket adaylari:", len(FORWARD_IDS))
print("Durma adaylari:", len(STOP_IDS))
print("Haric tutulan:", excluded)
print("Dosya:", OUTPUT)
print("Nihai egitim onayi: HAYIR")
print("Orijinal veriler korundu.")
print("Robot hareket ettirilmedi.")
