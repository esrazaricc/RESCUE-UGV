import json
from collections import Counter

import torch
import torch.nn.functional as F

from vla_pilot_v1 import (
    BASE, ACTIONS, VLAPilotV1,
    encode_text, encode_goal, load_image
)

manifest = BASE / "data/vla_dataset/vla_manifest_v1.jsonl"
checkpoint_path = BASE / "runs/vla_pilot_v1_smoke/pilot_v1.pt"

samples = [
    json.loads(line)
    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines()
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

modes = [
    "NORMAL",
    "GORUNTU_KAPALI",
    "METIN_KAPALI",
    "DURUM_KAPALI"
]

results = {
    mode: {
        "correct": 0,
        "loss": 0.0,
        "flips": 0,
        "predictions": Counter()
    }
    for mode in modes
}

with torch.inference_mode():
    for sample in samples:
        image = load_image(
            sample["image"]
        ).unsqueeze(0).to(device)

        tokens, length = encode_text(
            sample["instruction"]
        )

        tokens = tokens.unsqueeze(0).to(device)

        lengths = torch.tensor(
            [length], dtype=torch.long
        )

        state = encode_goal(
            sample
        ).unsqueeze(0).to(device)

        target = torch.tensor(
            [ACTIONS.index(sample["target_action"])],
            dtype=torch.long,
            device=device
        )

        baseline_prediction = None

        for mode in modes:
            current_image = image
            current_tokens = tokens
            current_lengths = lengths
            current_state = state

            if mode == "GORUNTU_KAPALI":
                current_image = torch.zeros_like(image)

            elif mode == "METIN_KAPALI":
                current_tokens, length0 = encode_text("")
                current_tokens = current_tokens.unsqueeze(0).to(device)
                current_lengths = torch.tensor([length0])

            elif mode == "DURUM_KAPALI":
                current_state = torch.zeros_like(state)

            logits = model(
                current_image,
                current_tokens,
                current_lengths,
                current_state
            )

            prediction = int(
                logits.argmax(dim=1).item()
            )

            loss = F.cross_entropy(
                logits, target
            ).item()

            results[mode]["loss"] += loss

            results[mode]["predictions"][
                ACTIONS[prediction]
            ] += 1

            if prediction == int(target.item()):
                results[mode]["correct"] += 1

            if mode == "NORMAL":
                baseline_prediction = prediction
            elif prediction != baseline_prediction:
                results[mode]["flips"] += 1

print("\n=== VLA GIRDI DUYARLILIK TESTI ===")
print("Model:", checkpoint_path.name)
print("Ornek:", len(samples))
print("Cihaz:", device)

for mode in modes:
    data = results[mode]

    accuracy = 100 * data["correct"] / len(samples)
    avg_loss = data["loss"] / len(samples)

    print(f"\n--- {mode} ---")
    print(f"Egitim verisi dogrulugu: %{accuracy:.2f}")
    print(f"Ortalama loss: {avg_loss:.4f}")
    print(f"Normalden farkli tahmin: {data['flips']}")
    print("Tahmin dagilimi:", dict(data["predictions"]))

print("\nNOT:")
print("Bu test bagimsiz basari testi degildir.")
print("Girdiyi kapatmak dagilim disi ornek olusturur.")
print("Robot hareket ettirilmedi.")
