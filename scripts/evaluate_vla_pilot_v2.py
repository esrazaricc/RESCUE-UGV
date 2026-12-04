import json
from collections import Counter

import torch

from vla_pilot_v1 import (
    BASE,
    ACTIONS,
    VLAPilotV1,
    encode_text,
    encode_goal,
    load_image,
)

MANIFEST = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"
CHECKPOINT = BASE / "runs/vla_pilot_v2_smoke/pilot_v1.pt"

samples = [
    json.loads(line)
    for line in MANIFEST.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

model = VLAPilotV1().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

matrix = [
    [0 for _ in ACTIONS]
    for _ in ACTIONS
]

predicted_counts = Counter()
mistakes = []

with torch.inference_mode():

    for sample in samples:
        image = load_image(sample["image"])
        tokens, length = encode_text(
            sample["instruction"]
        )
        state = encode_goal(sample)

        logits = model(
            image.unsqueeze(0).to(device),
            tokens.unsqueeze(0).to(device),
            torch.tensor([length]),
            state.unsqueeze(0).to(device)
        )

        prediction = ACTIONS[
            int(logits.argmax(dim=1).item())
        ]

        actual = sample["target_action"]

        true_id = ACTIONS.index(actual)
        pred_id = ACTIONS.index(prediction)

        matrix[true_id][pred_id] += 1
        predicted_counts[prediction] += 1

        if prediction != actual:
            mistakes.append({
                "episode": sample["episode"],
                "sample_id": sample["sample_id"],
                "actual": actual,
                "predicted": prediction,
            })

total = len(samples)
correct = sum(matrix[i][i] for i in range(len(ACTIONS)))

print("\n=== VLA PILOT V2 DEGERLENDIRME ===")
print("Veri sayisi:", total)
print("Egitim kumesinde dogru:", correct)
print("Egitim kumesi dogrulugu:", f"{correct/total:.2%}")

print("\n=== KARISIKLIK MATRISI ===")
print("Gercek \\ Tahmin  ILERI SOLA SAGA DUR")

for i, action in enumerate(ACTIONS):
    values = " ".join(
        f"{count:4d}" for count in matrix[i]
    )
    print(f"{action:14} {values}")

print("\n=== SINIF BASINA BASARI ===")

for i, action in enumerate(ACTIONS):
    actual_count = sum(matrix[i])
    correct_count = matrix[i][i]

    recall = (
        correct_count / actual_count
        if actual_count else 0
    )

    print(
        f"{action:5} | "
        f"Gercek: {actual_count:2d} | "
        f"Dogru: {correct_count:2d} | "
        f"Recall: {recall:.2%}"
    )

print("\n=== MODEL TAHMIN DAGILIMI ===")

for action in ACTIONS:
    print(action, predicted_counts[action])

print("\n=== ILK 15 HATA ===")

for item in mistakes[:15]:
    print(
        f'{item["episode"]} '
        f'#{item["sample_id"]:02d}: '
        f'{item["actual"]} -> {item["predicted"]}'
    )

print("\nToplam hata:", len(mistakes))
print("Bagimsiz test yapilmadi.")
print("Robot hareket ettirilmedi.")
