import json
import math
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from rescue_vla_v3 import RescueVLAV3
from vla_pilot_v1 import BASE, ACTIONS


SEED = 42
EPOCHS = 50
BATCH_SIZE = 8
LR = 0.0008

SOURCE = BASE / "runs/rescue_vla_v3/features_v2.pt"
OUTPUT = BASE / "runs/rescue_vla_v3/training_v1"

if OUTPUT.exists():
    raise SystemExit(
        "HATA: Egitim klasoru zaten mevcut. "
        "Onceki deney korunuyor."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

data = torch.load(
    SOURCE,
    map_location="cpu",
    weights_only=True
)

vision = data["vision_features"]
tokens = data["tokens"]
lengths = data["lengths"]
states = data["states"]
targets = data["targets"]
stop_targets = data["stop_targets"]

if vision.shape != (84, 576):
    raise SystemExit("HATA: Gorsel ozellik boyutu hatali.")

if tokens.shape != (84, 128):
    raise SystemExit("HATA: Metin boyutu hatali.")

if states.shape != (84, 8):
    raise SystemExit("HATA: Durum boyutu hatali.")

if stop_targets.shape != (84, 1):
    raise SystemExit("HATA: Durma hedefi boyutu hatali.")

if not torch.isfinite(vision).all():
    raise SystemExit("HATA: Gorsel ozelliklerde NaN/Inf var.")

if not torch.isfinite(states).all():
    raise SystemExit("HATA: Durum ozelliklerinde NaN/Inf var.")

counts = Counter(
    ACTIONS[int(x)]
    for x in targets.tolist()
)

if set(counts) != set(ACTIONS):
    raise SystemExit("HATA: Eylem siniflari eksik.")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = TensorDataset(
    vision,
    tokens,
    lengths,
    states,
    targets,
    stop_targets
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED)
)

model = RescueVLAV3().to(device)

weights = torch.tensor(
    [
        1.0 / math.sqrt(counts[action])
        for action in ACTIONS
    ],
    dtype=torch.float32,
    device=device
)

weights = weights / weights.mean()

action_loss_fn = nn.CrossEntropyLoss(
    weight=weights
)

stop_count = int(stop_targets.sum().item())
move_count = len(dataset) - stop_count

stop_weight = torch.tensor(
    [move_count / stop_count],
    dtype=torch.float32,
    device=device
)

stop_loss_fn = nn.BCEWithLogitsLoss(
    pos_weight=stop_weight
)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR,
    weight_decay=0.001
)

history = []

print("=== RESCUE-VLA V3 EGITIMI ===", flush=True)
print("Cihaz:", device)
print("Ornek sayisi:", len(dataset))
print("Eylemler:", dict(counts))
print("Epoch:", EPOCHS)
print("Batch:", BATCH_SIZE)
print("Durma kaybi: ETKIN")
print("Gorsel omurga: DONDURULMUS")
print("Bagimsiz test: YOK\n", flush=True)

for epoch in range(1, EPOCHS + 1):
    model.train()

    total_loss = 0.0

    for vf, tok, lng, state, y, stop_y in loader:
        vf = vf.to(device)
        tok = tok.to(device)
        state = state.to(device)
        y = y.to(device)
        stop_y = stop_y.to(device)

        optimizer.zero_grad()

        outputs = model.forward_features(
            vf, tok, lng, state
        )

        action_loss = action_loss_fn(
            outputs["action_logits"], y
        )

        stop_loss = stop_loss_fn(
            outputs["stop_logits"], stop_y
        )

        loss = action_loss + 0.6 * stop_loss

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * len(y)

    # Egitim verisi uzerinde tani amacli olcum.
    model.eval()

    with torch.inference_mode():
        outputs = model.forward_features(
            vision.to(device),
            tokens.to(device),
            lengths,
            states.to(device)
        )

        logits = outputs["action_logits"]
        stop_logits = outputs["stop_logits"]

        raw_predictions = logits.argmax(dim=1)

        stop_predictions = (
            torch.sigmoid(stop_logits).squeeze(1) >= 0.5
        )

        # Durma basligi DUR diyorsa DUR.
        # Aksi halde uc hareketten birini sec.
        movement_predictions = logits[:, :3].argmax(dim=1)

        combined_predictions = torch.where(
            stop_predictions,
            torch.full_like(movement_predictions, 3),
            movement_predictions
        )

        y_all = targets.to(device)
        stop_all = stop_targets.squeeze(1).to(device)

        raw_accuracy = (
            (raw_predictions == y_all)
            .float().mean().item()
        )

        combined_accuracy = (
            (combined_predictions == y_all)
            .float().mean().item()
        )

        stop_true_positive = (
            (stop_predictions == 1)
            & (stop_all == 1)
        ).sum().item()

        stop_recall = (
            stop_true_positive / stop_count
        )

    average_loss = total_loss / len(dataset)

    history.append({
        "epoch": epoch,
        "train_loss": round(average_loss, 6),
        "train_action_accuracy": round(raw_accuracy, 6),
        "train_combined_accuracy": round(combined_accuracy, 6),
        "train_stop_recall": round(stop_recall, 6)
    })

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Action: {raw_accuracy:.2%} | "
            f"Combined: {combined_accuracy:.2%} | "
            f"Stop Recall: {stop_recall:.2%}",
            flush=True
        )

OUTPUT.mkdir(parents=True)

checkpoint = OUTPUT / "rescue_vla_v3.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "architecture": "RescueVLAV3",
        "actions": ACTIONS,
        "stop_threshold": 0.5,
        "epochs": EPOCHS,
        "seed": SEED,
        "training_samples": len(dataset),
        "source_features": str(SOURCE)
    },
    checkpoint
)

(OUTPUT / "history.json").write_text(
    json.dumps(
        history,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== V3 EGITIM TAMAMLANDI ===")
print("Son loss:", round(average_loss, 4))
print("Hareket dogrulugu:", f"{raw_accuracy:.2%}")
print("Birlesik dogruluk:", f"{combined_accuracy:.2%}")
print("Durma recall:", f"{stop_recall:.2%}")
print("Model:", checkpoint)
print("Egitim kaydi:", OUTPUT / "history.json")
print("Bagimsiz test yapilmadi.")
print("Robot hareket ettirilmedi.")
