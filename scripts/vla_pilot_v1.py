import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torch.nn.utils.rnn import pack_padded_sequence


BASE = Path.home() / "rescue_ugv"

ACTIONS = ["ILERI", "SOLA", "SAGA", "DUR"]
MAX_TEXT_LEN = 128


def encode_text(text):
    raw = text.encode("utf-8")[:MAX_TEXT_LEN]
    length = max(1, len(raw))

    tokens = [b + 1 for b in raw]
    tokens += [0] * (MAX_TEXT_LEN - len(tokens))

    return torch.tensor(tokens, dtype=torch.long), length


def encode_goal(sample):
    goal = sample["goal_state"]
    lidar = sample["observation"]["lidar_front_m"]

    lidar_valid = (
        isinstance(lidar, (int, float))
        and math.isfinite(lidar)
    )

    lidar_value = (
        min(max(float(lidar), 0.0), 12.0) / 12.0
        if lidar_valid else 0.0
    )

    known = 0.0
    forward = 0.0
    turn = 0.0
    target = 0.0
    progress = 0.0
    remaining = 0.0

    if goal["type"] == "forward_distance":
        known = 1.0
        forward = 1.0

        distance = float(goal["target"])
        traveled = float(goal["progress"])

        target = min(max(distance, 0.0), 2.0) / 2.0

        if distance > 0:
            progress = traveled / distance
            remaining = 1.0 - progress

    elif goal["type"] == "turn_angle":
        known = 1.0
        turn = 1.0

        target = float(goal["target_rad"]) / math.pi
        progress = float(goal["progress_fraction"])
        remaining = float(goal["remaining_fraction"])

    progress = min(max(progress, 0.0), 1.5)
    remaining = min(max(remaining, 0.0), 1.5)

    return torch.tensor(
        [
            lidar_value,
            float(lidar_valid),
            known,
            forward,
            turn,
            target,
            progress,
            remaining
        ],
        dtype=torch.float32
    )


def load_image(relative_path):
    path = BASE / relative_path

    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((160, 120))
        pixels = np.asarray(image, dtype=np.float32).copy()

    return torch.from_numpy(pixels).permute(2, 0, 1) / 255.0


class VLAPilotV1(nn.Module):
    def __init__(self):
        super().__init__()

        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.text_embedding = nn.Embedding(
            257, 32, padding_idx=0
        )

        self.text_encoder = nn.GRU(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.action_head = nn.Sequential(
            nn.Linear(96 + 64 + 8, 96),
            nn.ReLU(),
            nn.Linear(96, len(ACTIONS))
        )

    def forward(self, images, tokens, lengths, states):
        visual_features = self.vision(images)

        embeddings = self.text_embedding(tokens)

        packed = pack_padded_sequence(
            embeddings,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.text_encoder(packed)
        language_features = hidden[-1]

        features = torch.cat(
            [visual_features, language_features, states],
            dim=1
        )

        return self.action_head(features)


def main():
    manifest = BASE / "data/vla_dataset/vla_manifest_v1.jsonl"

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

    model = VLAPilotV1().to(device)
    model.eval()

    # Iki farkli gosterimden ornek al.
    batch = [samples[0], samples[-1]]

    images = []
    tokens = []
    lengths = []
    states = []

    for sample in batch:
        image = load_image(sample["image"])
        text, length = encode_text(sample["instruction"])
        state = encode_goal(sample)

        images.append(image)
        tokens.append(text)
        lengths.append(length)
        states.append(state)

    images = torch.stack(images).to(device)
    tokens = torch.stack(tokens).to(device)
    lengths = torch.tensor(lengths, dtype=torch.long)
    states = torch.stack(states).to(device)

    with torch.no_grad():
        logits = model(images, tokens, lengths, states)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("\n=== RESCUE-UGV VLA PILOT V1 ===")
    print("Cihaz:", device)
    print("Veri sayisi:", len(samples))
    print("Model parametresi:", parameter_count)
    print("Goruntu tensörü:", tuple(images.shape))
    print("Metin tensörü:", tuple(tokens.shape))
    print("Durum tensörü:", tuple(states.shape))
    print("Model cikisi:", tuple(logits.shape))
    print("Eylemler:", ACTIONS)

    print("\nMODEL ILERI GECIS TESTI: BASARILI")
    print("Model henuz EGITILMEDI.")
    print("Robot hareket ettirilmedi.")


if __name__ == "__main__":
    main()
