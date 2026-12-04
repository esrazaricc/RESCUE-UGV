import json
import sys
from pathlib import Path
from collections import Counter

import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights

BASE = Path.home() / "rescue_ugv"
sys.path.insert(0, str(BASE / "scripts"))

from rescue_vla_v3 import RescueVLAV3
from vla_pilot_v1 import ACTIONS, encode_text, encode_goal

MANIFEST = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"
OUT = BASE / "runs/rescue_vla_v3/features_v2.pt"

if OUT.exists():
    raise SystemExit("HATA: Ozellik dosyasi zaten mevcut.")

records = [
    json.loads(line)
    for line in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(records) != 84:
    raise SystemExit("HATA: 84 ornek bekleniyordu.")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = RescueVLAV3().to(device)
model.eval()

preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()

features = []
tokens_list = []
lengths = []
states = []
targets = []
stop_targets = []
episodes = []

print("=== RESCUE-VLA V3 VERI HAZIRLIGI ===")
print("GPU:", device)
print("Ornek sayisi:", len(records))
print("Gorsel ozellikler hesaplaniyor...", flush=True)

with torch.inference_mode():
    for i, sample in enumerate(records, start=1):
        path = BASE / sample["image"]

        with Image.open(path) as img:
            image = preprocess(
                img.convert("RGB")
            ).unsqueeze(0).to(device)

        visual = model.vision(image)

        if visual.shape != (1, 576):
            raise RuntimeError("Gorsel ozellik boyutu hatali.")

        if not torch.isfinite(visual).all():
            raise RuntimeError("Gecersiz gorsel ozellik.")

        text, length = encode_text(
            sample["instruction"]
        )

        state = encode_goal(sample)

        label = sample["target_action"]

        if label not in ACTIONS:
            raise RuntimeError("Bilinmeyen hareket etiketi.")

        features.append(
            visual.squeeze(0).cpu().clone()
        )

        tokens_list.append(text)
        lengths.append(length)
        states.append(state)
        targets.append(ACTIONS.index(label))
        stop_targets.append(float(label == "DUR"))
        episodes.append(sample["episode"])

        if i % 20 == 0 or i == len(records):
            print(f"Hazirlanan: {i}/{len(records)}", flush=True)

data = {
    "vision_features": torch.stack(features),
    "tokens": torch.stack(tokens_list),
    "lengths": torch.tensor(lengths, dtype=torch.long),
    "states": torch.stack(states),
    "targets": torch.tensor(targets, dtype=torch.long),
    "stop_targets": torch.tensor(
        stop_targets, dtype=torch.float32
    ).unsqueeze(1),
    "episodes": episodes,
    "actions": ACTIONS,
    "source_manifest": MANIFEST.name,
}

assert data["vision_features"].shape == (84, 576)
assert data["tokens"].shape == (84, 128)
assert data["states"].shape == (84, 8)
assert data["stop_targets"].shape == (84, 1)

OUT.parent.mkdir(parents=True, exist_ok=True)
torch.save(data, OUT)

print("\n=== VERI HAZIRLIGI TAMAMLANDI ===")
print("Gorsel:", tuple(data["vision_features"].shape))
print("Metin:", tuple(data["tokens"].shape))
print("Durum:", tuple(data["states"].shape))
print("Durma hedefi:", tuple(data["stop_targets"].shape))
print("Etiket dagilimi:", dict(Counter(
    s["target_action"] for s in records
)))
print("Dosya:", OUT)
print("V1 ve V2 modelleri korundu.")
print("Model henuz egitilmedi.")
print("Robot hareket ettirilmedi.")
