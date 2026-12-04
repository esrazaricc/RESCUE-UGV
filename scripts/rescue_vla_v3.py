import json
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image
from torch.nn.utils.rnn import pack_padded_sequence

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

from vla_pilot_v1 import (
    BASE,
    ACTIONS,
    encode_text,
    encode_goal
)


class RescueVLAV3(nn.Module):
    def __init__(self):
        super().__init__()

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        backbone = mobilenet_v3_small(weights=weights)

        self.vision = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten()
        )

        # Ilk deneyde gorsel omurga dondurulacak.
        for p in self.vision.parameters():
            p.requires_grad = False

        self.text_embedding = nn.Embedding(
            257, 32, padding_idx=0
        )

        self.text_encoder = nn.GRU(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.vision_projection = nn.Sequential(
            nn.Linear(576, 128),
            nn.ReLU()
        )

        self.state_encoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(128 + 64 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        self.action_head = nn.Linear(
            64, len(ACTIONS)
        )

        self.stop_head = nn.Linear(64, 1)

        self.vision.eval()

    def train(self, mode=True):
        super().train(mode)

        # Dondurulmus BatchNorm istatistikleri
        # egitim sirasinda degismemeli.
        self.vision.eval()

        return self

    def forward(self, images, tokens, lengths, states):
        with torch.no_grad():
            visual = self.vision(images)

        return self.forward_features(
            visual, tokens, lengths, states
        )

    def forward_features(
        self, visual, tokens, lengths, states
    ):
        visual = self.vision_projection(visual)

        embedded = self.text_embedding(tokens)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.text_encoder(packed)
        language = hidden[-1]

        state_features = self.state_encoder(states)

        combined = torch.cat(
            [visual, language, state_features],
            dim=1
        )

        fused = self.fusion(combined)

        return {
            "action_logits": self.action_head(fused),
            "stop_logits": self.stop_head(fused)
        }


def main():
    print("=== RESCUE-VLA V3 MIMARI TESTI ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()

    manifest = (
        BASE / "data/vla_dataset/vla_manifest_v2.jsonl"
    )

    samples = [
        json.loads(line)
        for line in manifest.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    model = RescueVLAV3().to(device)
    model.eval()

    # Farkli gosterimlerden iki ornek.
    batch = [samples[0], samples[-1]]

    images = []
    tokens = []
    lengths = []
    states = []

    for sample in batch:
        image_path = BASE / sample["image"]

        with Image.open(image_path) as img:
            image = preprocess(img.convert("RGB"))

        text, length = encode_text(
            sample["instruction"]
        )

        state = encode_goal(sample)

        images.append(image)
        tokens.append(text)
        lengths.append(length)
        states.append(state)

    images = torch.stack(images).to(device)
    tokens = torch.stack(tokens).to(device)
    lengths = torch.tensor(lengths)
    states = torch.stack(states).to(device)

    with torch.inference_mode():
        outputs = model(
            images, tokens, lengths, states
        )

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("GPU:", device)
    print("Veri sayisi:", len(samples))
    print("Toplam parametre:", total)
    print("Egitilebilir parametre:", trainable)
    print("Goruntu:", tuple(images.shape))
    print("Metin:", tuple(tokens.shape))
    print("Durum:", tuple(states.shape))

    print(
        "Hareket cikisi:",
        tuple(outputs["action_logits"].shape)
    )

    print(
        "Durma cikisi:",
        tuple(outputs["stop_logits"].shape)
    )

    assert outputs["action_logits"].shape == (2, 4)
    assert outputs["stop_logits"].shape == (2, 1)

    for value in outputs.values():
        assert torch.isfinite(value).all()

    print("\nRESCUE-VLA V3 MIMARI TESTI: BASARILI")
    print("Model henuz egitilmedi.")
    print("Robot hareket ettirilmedi.")


if __name__ == "__main__":
    main()
