import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from vla_pilot_v1 import (
    BASE,
    ACTIONS,
    VLAPilotV1,
    encode_text,
    encode_goal,
    load_image,
)

MANIFEST = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"
OUTPUT = BASE / "runs/vla_pilot_v2_smoke"

EPOCHS = 25
BATCH_SIZE = 8
LEARNING_RATE = 0.001
SEED = 42

if OUTPUT.exists():
    raise SystemExit(
        "HATA: Egitim klasoru zaten mevcut. "
        "Eski deney korunuyor."
    )

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

samples = [
    json.loads(line)
    for line in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(samples) != 84:
    raise SystemExit(
        f"HATA: 84 ornek bekleniyordu, {len(samples)} bulundu."
    )

label_to_id = {
    label: i for i, label in enumerate(ACTIONS)
}

counts = Counter(
    s["target_action"] for s in samples
)

if set(counts) != set(ACTIONS):
    raise SystemExit("HATA: Eylem siniflari eksik.")

class VLADataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        sample = self.records[index]

        image = load_image(sample["image"])

        tokens, length = encode_text(
            sample["instruction"]
        )

        state = encode_goal(sample)

        target = label_to_id[
            sample["target_action"]
        ]

        return (
            image,
            tokens,
            length,
            state,
            target
        )


dataset = VLADataset(samples)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = VLAPilotV1().to(device)

# Az sayida bulunan eylemleri tamamen
# goz ardi etmemesi icin sinif agirliklari.
weights = torch.tensor(
    [
        1.0 / math.sqrt(counts[action])
        for action in ACTIONS
    ],
    dtype=torch.float32,
    device=device
)

weights = weights / weights.mean()

criterion = nn.CrossEntropyLoss(
    weight=weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

history = []

print("\n=== RESCUE-UGV VLA PILOT V2 EGITIMI ===")
print("GPU:", device)
print("Ornek sayisi:", len(dataset))
print("Eylem dagilimi:", dict(counts))
print("Epoch:", EPOCHS)
print("Batch:", BATCH_SIZE)

print("\nBu bir egitim-hatti pilotudur.")
print("Bagimsiz test basarisi olculmeyecek.\n")

for epoch in range(1, EPOCHS + 1):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, tokens, lengths, states, targets in loader:
        images = images.to(device)
        tokens = tokens.to(device)
        states = states.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(
            images,
            tokens,
            lengths,
            states
        )

        loss = criterion(logits, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        batch_size = targets.size(0)

        total_loss += loss.item() * batch_size

        predicted = logits.argmax(dim=1)

        correct += (
            predicted == targets
        ).sum().item()

        total += batch_size

    avg_loss = total_loss / total
    accuracy = correct / total

    history.append({
        "epoch": epoch,
        "train_loss": round(avg_loss, 6),
        "train_accuracy": round(accuracy, 6)
    })

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Acc: {accuracy:.2%}",
            flush=True
        )


OUTPUT.mkdir(parents=True)

checkpoint = OUTPUT / "pilot_v1.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "actions": ACTIONS,
        "epochs": EPOCHS,
        "architecture": "VLAPilotV1",
        "seed": SEED,
        "training_samples": len(samples)
    },
    checkpoint
)

(OUTPUT / "history.json").write_text(
    json.dumps(
        history,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n=== EGITIM TAMAMLANDI ===")
print("Son egitim loss:", round(avg_loss, 4))
print("Son egitim accuracy:", f"{accuracy:.2%}")
print("Model:", checkpoint)
print("Egitim kaydi:", OUTPUT / "history.json")
print("Bagimsiz test yapilmadi.")
print("Robot hareket ettirilmedi.")
