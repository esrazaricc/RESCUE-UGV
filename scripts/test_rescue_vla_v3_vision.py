import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from rescue_vla_v3 import RescueVLAV3
from vla_pilot_v1 import BASE, ACTIONS

SOURCE = BASE / "runs/rescue_vla_v3/features_v2.pt"
CHECKPOINT = (
    BASE / "runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

data = torch.load(
    SOURCE,
    map_location="cpu",
    weights_only=True
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

model = RescueVLAV3().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

vision = data["vision_features"].to(device)
tokens = data["tokens"].to(device)
lengths = data["lengths"]
states = data["states"].to(device)
targets = data["targets"].to(device)

episodes = data["episodes"]
n = len(episodes)

assert n == 84

groups = defaultdict(list)

for i, episode in enumerate(episodes):
    groups[episode].append(i)

# Ayni gosterim icinde farkli zamanlardan
# gelen gorsel ozellikleri degistir.
within = list(range(n))

for indices in groups.values():
    shift = max(1, len(indices) // 2)

    for position, index in enumerate(indices):
        within[index] = indices[
            (position + shift) % len(indices)
        ]

# Farkli gosterimlerden gercek goruntuler kullan.
rng = random.Random(42)
across = []

for i, episode in enumerate(episodes):
    alternatives = [
        j for j in range(n)
        if episodes[j] != episode
    ]

    across.append(rng.choice(alternatives))

def predict(vf):
    with torch.inference_mode():
        output = model.forward_features(
            vf, tokens, lengths, states
        )

        logits = output["action_logits"]

        stop_prob = torch.sigmoid(
            output["stop_logits"]
        ).squeeze(1)

        movement = logits[:, :3].argmax(dim=1)

        decisions = torch.where(
            stop_prob >= 0.5,
            torch.full_like(movement, 3),
            movement
        )

        action_loss = F.cross_entropy(
            logits, targets
        ).item()

        return (
            decisions,
            stop_prob,
            action_loss
        )

baseline, baseline_stop, baseline_loss = predict(
    vision
)

tests = {
    "NORMAL": vision,
    "AYNI_GOSTERIM_ICINDE": vision[within],
    "FARKLI_GOSTERIMDEN": vision[across]
}

print("=== RESCUE-VLA V3 GORSEL DUYARLILIK ===")
print("Cihaz:", device)
print("Ornek sayisi:", n)
print("Gosterim sayisi:", len(groups))

for name, vf in tests.items():
    decisions, stop_prob, loss = predict(vf)

    correct = int(
        (decisions == targets).sum().item()
    )

    flips = int(
        (decisions != baseline).sum().item()
    )

    stop_change = (
        (stop_prob - baseline_stop)
        .abs()
        .mean()
        .item()
    )

    print(f"\n--- {name} ---")
    print("Dogru:", f"{correct}/{n}")
    print("Dogruluk:", f"%{100 * correct / n:.2f}")
    print("Degisen hareket karari:", flips)
    print("Ortalama action loss:", round(loss, 4))
    print(
        "Ort. durma olasiligi degisimi:",
        round(stop_change, 6)
    )

print("\n=== YORUM NOTU ===")
print("Goruntu karistirma bir duyarlilik testidir.")
print("Bagimsiz test basarisi degildir.")
print("Model yeniden egitilmedi.")
print("Robot hareket ettirilmedi.")
