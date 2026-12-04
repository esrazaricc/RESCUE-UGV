import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torchvision.models as torchvision_models

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE / 'scripts'))

import rescue_vla_v3 as vla_module
from vla_pilot_v1 import ACTIONS

FEATURES = BASE / 'runs/rescue_vla_v3/features_v2.pt'
CHECKPOINT = BASE / 'runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt'
OUTPUT = BASE / 'runs/rescue_vla_v3/modalite_testi_v1.json'


def offline_mobilenet(weights=None):
    return torchvision_models.mobilenet_v3_small(weights=None)


vla_module.mobilenet_v3_small = offline_mobilenet


def alternative_indices(episodes, seed):
    rng = random.Random(seed)
    n = len(episodes)
    answer = []
    for i in range(n):
        other = [j for j in range(n) if episodes[j] != episodes[i]]
        if not other:
            raise RuntimeError('Farkli gosterim bulunamadi.')
        answer.append(rng.choice(other))
    return torch.tensor(answer, dtype=torch.long)


def predict(model, vision, tokens, lengths, states, threshold):
    with torch.inference_mode():
        output = model.forward_features(vision, tokens, lengths, states)
        logits = output['action_logits']
        prob = torch.sigmoid(output['stop_logits']).flatten()
        movement = logits[:, :3].argmax(dim=1)
        selected = torch.where(prob >= threshold, torch.full_like(movement, 3), movement)
        confidence = torch.softmax(logits, dim=1)
    return selected, prob, confidence


def main():
    print('=== RESCUE-VLA V3 MODALITE ETKISI TESTI ===', flush=True)
    print('Cevrimdisi test: model yeniden egitilmez, robot hareket etmez.')
    print('Yalnizca daha onceki 84 egitim ornegi kullanilir.')

    if not FEATURES.is_file() or not CHECKPOINT.is_file():
        raise SystemExit('Model veya ozellik dosyasi eksik.')

    data = torch.load(FEATURES, map_location='cpu', weights_only=True)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if list(checkpoint['actions']) != list(ACTIONS):
        raise SystemExit('Modeldeki eylem sirasi ile kod uyusmuyor.')

    episodes = data['episodes']
    vision = data['vision_features'].float()
    tokens = data['tokens'].long()
    lengths = data['lengths'].long()
    states = data['states'].float()
    targets = data['targets'].long()
    n = len(episodes)
    if not (n == 84 == len(vision) == len(tokens) == len(states) == len(targets)):
        raise SystemExit('Ornek sayilari uyusmuyor.')

    model = vla_module.RescueVLAV3().cpu()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    threshold = float(checkpoint.get('stop_threshold', 0.5))

    baseline, baseline_stop, baseline_conf = predict(model, vision, tokens, lengths, states, threshold)
    index = alternative_indices(episodes, 42)
    cases = {
        'ORIJINAL': (vision, tokens, lengths, states),
        'GORUNTU_DEGISTIR': (vision[index], tokens, lengths, states),
        'DIL_DEGISTIR': (vision, tokens[index], lengths[index], states),
        'DURUM_DEGISTIR': (vision, tokens, lengths, states[index]),
    }
    results = {}

    for name, (vf, tok, lng, st) in cases.items():
        predictions, stop, _ = predict(model, vf, tok, lng, st, threshold)
        correct = int((predictions == targets).sum().item())
        flipped = int((predictions != baseline).sum().item())
        stop_difference = float((stop - baseline_stop).abs().mean().item())
        results[name] = {
            'correct': correct,
            'total': n,
            'accuracy': round(correct / n, 6),
            'decision_changes': flipped,
            'mean_stop_probability_change': round(stop_difference, 6),
        }
        print(f'{name:17s} | dogru={correct:2d}/{n} | karar_degisti={flipped:2d} | durma_farki={stop_difference:.5f}')

    groups = defaultdict(list)
    for i, episode in enumerate(episodes):
        groups[episode].append(i)

    print('\n=== HER GOSTERIMDEN BIR EGITIM ORNEGI ===')
    examples = []
    for episode, ids in sorted(groups.items()):
        i = ids[0]
        prediction = ACTIONS[int(baseline[i])]
        target = ACTIONS[int(targets[i])]
        stop_probability = round(float(baseline_stop[i]), 4)
        print(f'{episode}: hedef={target}, tahmin={prediction}, durma_olasiligi={stop_probability:.4f}')
        examples.append({'episode': episode, 'index': i, 'target': target, 'prediction': prediction, 'stop_probability': stop_probability})

    report = {
        'model': 'RescueVLAV3',
        'dataset': '84 egitim ornegi',
        'note': 'Bu test girdi duyarliligini inceler; bagimsiz test veya sahada basari kaniti degildir.',
        'stop_threshold': threshold,
        'actions': list(ACTIONS),
        'results': results,
        'examples': examples,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nRAPOR:', OUTPUT)
    print('Bagimsiz test: YOK')
    print('Robot hareketi: YOK')


if __name__ == '__main__':
    main()
