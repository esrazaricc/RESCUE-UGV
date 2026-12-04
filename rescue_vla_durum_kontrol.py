from pathlib import Path
from collections import Counter, defaultdict
import json
import torch

base = Path.home() / 'rescue_ugv'
checkpoint_path = base / 'runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt'
features_path = base / 'runs/rescue_vla_v3/features_v2.pt'
manifest_path = base / 'data/vla_dataset/vla_manifest_v2.jsonl'
history_path = base / 'runs/rescue_vla_v3/training_v1/history.json'

required = [checkpoint_path, features_path, manifest_path, history_path]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    print('EKSIK DOSYALAR:')
    print('\n'.join(missing))
    raise SystemExit(1)

checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
features = torch.load(features_path, map_location='cpu', weights_only=True)
manifest = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line.strip()]
history = json.loads(history_path.read_text(encoding='utf-8'))
actions = list(checkpoint.get('actions', []))
episode_actions = defaultdict(Counter)
for item in manifest:
    episode_actions[str(item.get('episode', 'UNKNOWN'))][str(item.get('target_action', 'UNKNOWN'))] += 1

print('=== RESCUE-VLA V3 CEVRIMDISI DENETIM ===')
print('Model mimarisi:', checkpoint.get('architecture'))
print('Eylemler:', actions)
print('Model epoch:', checkpoint.get('epochs'))
print('Checkpoint egitim ornegi:', checkpoint.get('training_samples'))
print('Manifest ornegi:', len(manifest))
print('Gosterim sayisi:', len(episode_actions))
print('Benzersiz komut:', len({str(m.get('instruction', '')) for m in manifest}))
print('Eylem dagilimi:', dict(Counter(m.get('target_action') for m in manifest)))
print('Onaylanan ornek:', sum(m.get('final_training_approved') is True for m in manifest), '/', len(manifest))
print('Egitim gecmisi:', len(history), 'epoch')
print('Son epoch:', history[-1] if history else None)
print('Tensor sekilleri:')
for k in ('vision_features', 'tokens', 'lengths', 'states', 'targets', 'stop_targets'):
    value = features.get(k)
    print(' ', k, tuple(value.shape) if isinstance(value, torch.Tensor) else 'YOK')

print('Gosterim basina eylemler:')
for episode, counts in sorted(episode_actions.items()):
    print(' ', episode, dict(counts))

consistency = True
if len(manifest) != len(features['targets']):
    print('UYARI: Manifest ve hedef sayilari farkli')
    consistency = False
if len(manifest) == len(features['targets']) and actions:
    for i, m in enumerate(manifest):
        label_idx = int(features['targets'][i].item())
        if label_idx < 0 or label_idx >= len(actions) or actions[label_idx] != m.get('target_action'):
            print('UYARI: Etiket uyusmazligi:', i)
            consistency = False
            break
if len(manifest) == len(features.get('episodes', [])):
    for i, m in enumerate(manifest):
        if m.get('episode') != features['episodes'][i]:
            print('UYARI: Episode uyusmazligi:', i)
            consistency = False
            break
print('Etiket-episode tutarliligi:', 'OK' if consistency else 'SORUN VAR')
print('Bu test robotu hareket ettirmez, ag kullanmaz ve bagimsiz basari olcmez.')
