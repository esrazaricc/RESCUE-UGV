import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE / 'scripts'))
sys.path.insert(0, str(BASE))

import rescue_vla_v3 as v3
from rescue_vla_v4_veri_denetle import SECTORS, vec, validate_scenario

SOURCE_CHECKPOINT = BASE / 'runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt'
SOURCE_FEATURES = BASE / 'runs/rescue_vla_v3/features_v2.pt'
OBSERVATIONS = BASE / 'runs/rescue_vla_v4/observations'
OUTPUT = BASE / 'runs/rescue_vla_v4/model_init_v3_transfer.pt'


class RescueVLAV4(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.policy = base_model
        old = self.policy.state_encoder[0]
        if old.in_features != 8 or old.out_features != 32:
            raise RuntimeError('V3 durum kodlayicisi beklenen 8 -> 32 yapisinda degil')
        expanded = nn.Linear(35, 32)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :8].copy_(old.weight)
            expanded.bias.copy_(old.bias)
        self.policy.state_encoder[0] = expanded
        self.eval()

    def forward_features(self, visual, tokens, lengths, states):
        if states.ndim != 2 or states.shape[1] != 35:
            raise ValueError('V4 durum girdisi 35 boyutlu olmali (8 V3 + 27 LiDAR)')
        return self.policy.forward_features(visual, tokens, lengths, states)


def load_v3_offline():
    if not SOURCE_CHECKPOINT.is_file():
        raise FileNotFoundError(str(SOURCE_CHECKPOINT))
    checkpoint = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=True)
    original = v3.mobilenet_v3_small
    try:
        v3.mobilenet_v3_small = lambda weights=None: mobilenet_v3_small(weights=None)
        model = v3.RescueVLAV3().cpu()
    finally:
        v3.mobilenet_v3_small = original
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    return model, checkpoint


def inspect_records():
    counts = Counter()
    approved = 0
    invalid_names = 0
    pair = {}
    for path in sorted(OBSERVATIONS.glob('*/observation.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        valid, reason = validate_scenario(record)
        if not valid:
            invalid_names += 1
        annotation_path = path.parent / 'annotation_candidate.json'
        annotation = json.loads(annotation_path.read_text(encoding='utf-8')) if annotation_path.is_file() else {}
        label = annotation.get('candidate_action_label') or record.get('candidate_action_label')
        counts[str(label)] += 1
        if annotation.get('approved_for_training') is True and annotation.get('annotation_state') == 'APPROVED' and valid:
            approved += 1
        key = record.get('scenario')
        if key in ('on_kapali_sol_acik', 'on_kapali_sag_acik'):
            image = path.parent / record.get('image_file', 'camera.png')
            pair[key] = (hashlib.sha256(image.read_bytes()).hexdigest(), vec(record))
        print(f'Kayit: {path.parent.name} | {key} | etiket={label} | {reason}')
    if len(pair) == 2:
        left = pair['on_kapali_sol_acik']
        right = pair['on_kapali_sag_acik']
        print('Sol/Sag RGB ayni:', left[0] == right[0])
        print('Sol/Sag V4 LiDAR farkli:', left[1] != right[1])
    return {'approved': approved, 'invalid_scenario_names': invalid_names, 'candidates': dict(counts)}


def main():
    print('=== RESCUE-VLA V4 MIMARI BASLANGICI ===')
    print('Robot hareketi: YOK | Egitim: YOK | Internet: YOK')
    v3_model, checkpoint = load_v3_offline()
    source = torch.load(SOURCE_FEATURES, map_location='cpu', weights_only=True)
    features = source['vision_features'][:8].cpu()
    tokens = source['tokens'][:8].cpu()
    lengths = source['lengths'][:8].cpu()
    states_v3 = source['states'][:8].cpu()
    if features.shape[1] != 576 or states_v3.shape[1] != 8:
        raise RuntimeError('V3 kaynak ozellik boyutlari uyusmuyor')
    with torch.inference_mode():
        before = v3_model.forward_features(features, tokens, lengths, states_v3)
    model_v4 = RescueVLAV4(v3_model)
    states_v4 = torch.cat([states_v3, torch.zeros(len(states_v3), 27)], dim=1)
    with torch.inference_mode():
        after = model_v4.forward_features(features, tokens, lengths, states_v4)
    action_difference = (before['action_logits'] - after['action_logits']).abs().max().item()
    stop_difference = (before['stop_logits'] - after['stop_logits']).abs().max().item()
    if action_difference > 1e-5 or stop_difference > 1e-5:
        raise RuntimeError(f'V3 agirlik transferi eslesmedi: {action_difference}, {stop_difference}')
    print('V3 durum boyutu: 8')
    print('V4 durum boyutu: 35 (V3 8 + 9 sektor x 3 = 27)')
    print('V3 -> V4 action maksimum fark:', round(action_difference, 8))
    print('V3 -> V4 stop maksimum fark:', round(stop_difference, 8))
    print('Yeni LiDAR agirliklari: 0 ile baslatildi, egitim gerektirir')
    records = inspect_records()
    print('Onayli gozlem:', records['approved'])
    print('Senaryo adi uyusmazligi:', records['invalid_scenario_names'])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists():
        print('Checkpoint zaten mevcut, uzerine yazilmadi:', OUTPUT)
    else:
        torch.save({
            'architecture': 'RescueVLAV4',
            'model_state_dict': model_v4.state_dict(),
            'actions': checkpoint['actions'],
            'state_features': 35,
            'state_order': 'V3_8_then_LiDAR_27',
            'lidar_sectors': list(SECTORS),
            'lidar_features_per_sector': ['min_m', 'p10_m', 'valid_beam_ratio'],
            'parent_model': str(SOURCE_CHECKPOINT),
            'training_completed': False,
            'trained_on_v4_observations': False,
            'training_approved_observations_at_init': records['approved'],
        }, OUTPUT)
        print('V4 baslangic agirliklari kaydedildi:', OUTPUT)
    print('SONUC: V4_MIMARI_HAZIR_EGITIM_YOK')


if __name__ == '__main__':
    main()
