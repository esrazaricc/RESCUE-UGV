import json
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "rescue_ugv/data/vla_dataset/demo_001"
SOURCE = ROOT / "samples.jsonl"
TARGET = ROOT / "verified_candidates.jsonl"

if TARGET.exists():
    raise SystemExit(
        "HATA: Dogrulanmis aday dosyasi zaten var."
    )

samples = [
    json.loads(line)
    for line in SOURCE.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

accepted = []
rejected = []

for sample in samples:
    request = sample["requested_action"]
    action = sample["applied_action"]

    valid = (
        sample["label_type"] == "teacher_request_applied"
        and request["age_s"] is not None
        and request["age_s"] <= 0.25
        and action["age_s"] <= 0.15
        and request["linear_x"] is not None
        and request["angular_z"] is not None
        and abs(
            request["linear_x"] - action["linear_x"]
        ) < 0.001
        and abs(
            request["angular_z"] - action["angular_z"]
        ) < 0.001
    )

    if valid:
        if abs(action["linear_x"]) < 0.001 and \
           abs(action["angular_z"]) < 0.001:
            sample["action_class"] = "stop"

        elif action["linear_x"] > 0.001 and \
             abs(action["angular_z"]) < 0.001:
            sample["action_class"] = "forward"

        else:
            sample["action_class"] = "other"

        sample["quality_status"] = "candidate_for_review"
        accepted.append(sample)

    else:
        rejected.append(sample["sample_id"])

with TARGET.open("w", encoding="utf-8") as f:
    for sample in accepted:
        f.write(
            json.dumps(sample, ensure_ascii=False)
            + "\n"
        )

counts = Counter(
    item["action_class"] for item in accepted
)

print("\n=== VLA VERI KALITE KONTROLU ===")
print("Toplam ornek:", len(samples))
print("Eslesmesi uygun aday:", len(accepted))
print("Ileri hareket:", counts["forward"])
print("Durma:", counts["stop"])
print("Diger hareket:", counts["other"])
print("Ayrilan ornekler:", rejected)
print("Kayit:", TARGET)
print("\nBu dosya egitim oncesi aday listesidir.")
print("Gorsel ve zamansal denetim devam edecek.")
