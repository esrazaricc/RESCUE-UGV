import json
from collections import defaultdict

import torch

from vla_pilot_v1 import (
    BASE, ACTIONS, VLAPilotV1,
    encode_text, encode_goal, load_image
)

manifest = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"
checkpoint_path = BASE / "runs/vla_pilot_v2_smoke/pilot_v1.pt"

samples = [
    json.loads(line)
    for line in manifest.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model = VLAPilotV1().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

def goal_completed(goal):
    if goal["type"] == "forward_distance":
        target = float(goal["target"])
        if target <= 0:
            return False
        return float(goal["progress"]) >= target

    if goal["type"] == "turn_angle":
        return float(goal["progress_fraction"]) >= 1.0

    return False

stats = defaultdict(
    lambda: {"total": 0, "model": 0, "guard": 0}
)

changes = []
errors = []

with torch.inference_mode():
    for sample in samples:
        image = load_image(
            sample["image"]
        ).unsqueeze(0).to(device)

        tokens, length = encode_text(sample["instruction"])

        state = encode_goal(
            sample
        ).unsqueeze(0).to(device)

        logits = model(
            image,
            tokens.unsqueeze(0).to(device),
            torch.tensor([length]),
            state
        )

        prediction = ACTIONS[
            int(logits.argmax(dim=1).item())
        ]

        guarded = (
            "DUR"
            if goal_completed(sample["goal_state"])
            else prediction
        )

        actual = sample["target_action"]
        episode = sample["episode"]

        stats[episode]["total"] += 1
        stats[episode]["model"] += int(prediction == actual)
        stats[episode]["guard"] += int(guarded == actual)

        if guarded != actual:
            goal = sample["goal_state"]

            if goal["type"] == "forward_distance":
                target_distance = float(goal["target"])
                progress = (
                    float(goal["progress"]) / target_distance
                    if target_distance > 0 else None
                )
            elif goal["type"] == "turn_angle":
                progress = float(goal["progress_fraction"])
            else:
                progress = None

            errors.append({
                "episode": episode,
                "sample_id": sample["sample_id"],
                "actual": actual,
                "prediction": prediction,
                "guarded": guarded,
                "progress": progress
            })

        if guarded != prediction:
            changes.append({
                "episode": episode,
                "actual": actual,
                "before": prediction,
                "after": guarded
            })

print("\n=== VLA PILOT V2 GOREV TAMAMLAMA TESTI ===")

total = model_correct = guard_correct = 0

for episode in sorted(stats):
    s = stats[episode]
    total += s["total"]
    model_correct += s["model"]
    guard_correct += s["guard"]

    print(f"\n{episode}")
    print(f"Ornek: {s['total']}")
    print(f"Yalniz model: {s['model']}/{s['total']}")
    print(f"Model + kural: {s['guard']}/{s['total']}")

print("\n=== GENEL SONUC ===")
print(f"Yalniz model: {model_correct}/{total}")
print(f"Model + kural: {guard_correct}/{total}")
print("Kuralla degisen tahmin:", len(changes))

print("\n=== ILK 5 DEGISIKLIK ===")
for change in changes[:5]:
    print(change)

print("\nNOT:")
print("Bu bir egitim verisi kontroludur.")
print("Kural, modelin ogrenme basarisini artirmis sayilmaz.")
print("Bagimsiz test yapilmadi.")
print("Robot hareket ettirilmedi.")

print("\n=== VLA V2 KALAN HATALAR ===")

for error in errors:
    progress = error["progress"]

    progress_text = (
        "HEDEF BELIRSIZ"
        if progress is None
        else f"%{progress * 100:.1f}"
    )

    print(
        f"{error['episode']} "
        f"#{error['sample_id']:02d} | "
        f"Gercek: {error['actual']} | "
        f"Model: {error['prediction']} | "
        f"Kural sonrasi: {error['guarded']} | "
        f"Ilerleme: {progress_text}"
    )

print("\nToplam kalan hata:", len(errors))
print("Robot hareket ettirilmedi.")
