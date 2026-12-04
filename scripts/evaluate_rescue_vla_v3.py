import json
from collections import Counter

import torch

from rescue_vla_v3 import RescueVLAV3
from vla_pilot_v1 import BASE, ACTIONS

FEATURES = BASE / "runs/rescue_vla_v3/features_v2.pt"
CHECKPOINT = (
    BASE / "runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt"
)
MANIFEST = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

data = torch.load(
    FEATURES, map_location="cpu", weights_only=True
)

checkpoint = torch.load(
    CHECKPOINT, map_location="cpu", weights_only=True
)

records = [
    json.loads(line)
    for line in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(records) != 84:
    raise SystemExit("HATA: 84 ornek bulunamadi.")

if list(checkpoint["actions"]) != ACTIONS:
    raise SystemExit("HATA: Model eylem sirasi farkli.")

for i, record in enumerate(records):
    if record["episode"] != data["episodes"][i]:
        raise SystemExit("HATA: Episode sirasi uyusmuyor.")

    if ACTIONS.index(record["target_action"]) != int(
        data["targets"][i]
    ):
        raise SystemExit("HATA: Etiket sirasi uyusmuyor.")

model = RescueVLAV3().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

with torch.inference_mode():
    outputs = model.forward_features(
        data["vision_features"].to(device),
        data["tokens"].to(device),
        data["lengths"],
        data["states"].to(device)
    )

    logits = outputs["action_logits"]

    raw = logits.argmax(dim=1).cpu()

    stop_prob = torch.sigmoid(
        outputs["stop_logits"]
    ).squeeze(1)

    stop_pred = stop_prob >= 0.5

    move_pred = logits[:, :3].argmax(dim=1)

    combined = torch.where(
        stop_pred,
        torch.full_like(move_pred, 3),
        move_pred
    ).cpu()

    stop_prob = stop_prob.cpu()

targets = data["targets"]

matrix = [
    [0] * len(ACTIONS)
    for _ in ACTIONS
]

episode_stats = {}
errors = []

for i, record in enumerate(records):
    actual = int(targets[i])
    predicted = int(combined[i])

    matrix[actual][predicted] += 1

    episode = record["episode"]

    if episode not in episode_stats:
        episode_stats[episode] = [0, 0]

    episode_stats[episode][1] += 1
    episode_stats[episode][0] += int(actual == predicted)

    if actual != predicted:
        errors.append({
            "episode": episode,
            "sample_id": record["sample_id"],
            "actual": ACTIONS[actual],
            "predicted": ACTIONS[predicted],
            "stop_probability": round(
                float(stop_prob[i]), 4
            )
        })

raw_correct = int((raw == targets).sum())
combined_correct = int((combined == targets).sum())

tp = sum(
    matrix[3][3:4]
)
fn = sum(matrix[3][:3])
fp = sum(matrix[i][3] for i in range(3))
tn = sum(matrix[i][j] for i in range(3) for j in range(3))

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

print("\n=== RESCUE-VLA V3 DEGERLENDIRME ===")
print("Cihaz:", device)
print("Ornek:", len(records))
print("Ham model dogru:", raw_correct, "/84")
print("Birlesik model dogru:", combined_correct, "/84")

print("\n=== KARISIKLIK MATRISI ===")
print("Gercek \\ Tahmin  ILERI SOLA SAGA DUR")

for i, label in enumerate(ACTIONS):
    values = " ".join(
        f"{v:4d}" for v in matrix[i]
    )
    print(f"{label:14} {values}")

print("\n=== SINIF BAZINDA BASARI ===")

for i, label in enumerate(ACTIONS):
    total = sum(matrix[i])
    correct = matrix[i][i]
    percentage = 100 * correct / total if total else 0

    print(
        f"{label:5} | "
        f"{correct}/{total} | "
        f"Recall: %{percentage:.2f}"
    )

print("\n=== DURMA ANALIZI ===")
print("Dogru DUR (TP):", tp)
print("Kacirilan DUR (FN):", fn)
print("Yanlis DUR (FP):", fp)
print("Dogru hareket (TN):", tn)
print("DUR precision:", f"%{precision*100:.2f}")
print("DUR recall:", f"%{recall*100:.2f}")

print("\n=== GOSTERIM BAZINDA ===")

for episode, (correct, total) in sorted(
    episode_stats.items()
):
    print(f"{episode}: {correct}/{total}")

print("\n=== HATALI ORNEKLER ===")

for error in errors:
    print(error)

print("\nToplam hata:", len(errors))
print("Bu sonuclar EGITIM KUMESINE aittir.")
print("Bagimsiz test yapilmadi.")
print("Robot hareket ettirilmedi.")
