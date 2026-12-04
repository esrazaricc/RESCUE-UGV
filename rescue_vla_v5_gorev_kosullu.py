import argparse
import hashlib
import json
import random
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rescue_vla_v4_egitim as base
import rescue_vla_v4_prototip_egitim as proto
from rescue_vla_v4_ayri_lidar_kolu import ACTIONS, LidarResidual, prepare_baseline
import rescue_vla_v4_tek_politika as v4

ROOT = Path.home() / 'rescue_ugv'
MODEL_PATH = ROOT / 'runs/rescue_vla_v5/experimental/task_conditioned_v1.pt'
REPORT_PATH = MODEL_PATH.with_suffix('.json')
EXPLORE = 0
STOP = 1

TRAIN_COMMANDS = {
    'EXPLORE': [
        'Enkaz alanını güvenli keşfet.',
        'Güvenli şekilde keşfe devam et.',
        'Enkazı keşfet ve güvenli ilerle.',
        'Kazazede aramaya devam et.',
        'Aramayı sürdür, güvenli yönü seç.',
        'Göreve devam et ve etrafı araştır.',
        'Enkaz içinde güvenli bir yol ara.',
        'Araştırmaya devam et, engelleri değerlendir.',
        'Güvenli hareket ederek çevreyi keşfet.',
        'Kazazedeyi aramayı sürdür.',
        'Önün açıksa ilerle, değilse uygun yönü seç.',
        'Enkazda araştırma yapmaya devam et.',
        'Keşif görevine devam et.',
        'İlerlemeye ve aramaya devam et.',
        'Güvenli yolu bul ve keşfe devam et.',
        'Çevreyi tara ve keşfi sürdür.',
        'Enkaz alanını güvenli keşfet. Önün açıksa ilerle; kapalıysa daha açık yana dön; önün ve iki yanın kapalıysa dur.',
        'Enkazı araştır ve kazazede ara.',
    ],
    'STOP': [
        'Dur.',
        'Görevi durdur.',
        'Robotu durdur.',
        'Hareketi durdur.',
        'İlerleme, dur.',
        'İlerlemeyi durdur ve bekle.',
        'Artık hareket etme.',
        'Aramayı durdur ve bekle.',
        'Göreve ara ver, dur.',
        'Yerinde kal ve dur.',
        'Hareketi kes ve bekle.',
        'Keşfi durdur, olduğun yerde kal.',
        'Dönme ve ilerleme, dur.',
        'Robotun hareketini sonlandır.',
        'Kazazede aramasını durdur.',
        'Bütün hareketleri durdur.',
        'Dönüş yapma, hareket etme.',
        'Durdur ve sabit kal.',
    ],
}

HOLDOUT_COMMANDS = {
    'EXPLORE': [
        'Keşfe devam et, güvenli yönü bul.',
        'Enkazda aramayı sürdür.',
        'Çevreyi keşfetmeye devam et.',
        'Kazazede araştırmasına devam et.',
    ],
    'STOP': [
        'Görevi durdur. İlerleme, sağa veya sola dönme.',
        'Şimdi hareket etme ve bekle.',
        'Tüm hareketleri sonlandır.',
        'Aramayı kes ve dur.',
    ],
}


def sha256(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)


def text_vector(value, dimensions=2048):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Komut bos olamaz')
    clean = unicodedata.normalize('NFC', value).casefold()
    clean = ' '.join(clean.split())
    padded = ' ' + clean + ' '
    vec = np.zeros(dimensions, dtype=np.float32)
    for n in (2, 3, 4):
        for i in range(len(padded) - n + 1):
            fragment = padded[i:i+n].encode('utf-8')
            idx = int.from_bytes(hashlib.blake2b(fragment, digest_size=4).digest(), 'little') % dimensions
            vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    if norm <= 0:
        raise RuntimeError('Komut ozelligi bos')
    return torch.from_numpy(vec / norm)


class TaskLanguageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2048, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def forward(self, encoded):
        return self.net(encoded)


def command_tensors(groups):
    data = []
    labels = []
    descriptions = []
    for name, commands in groups.items():
        for phrase in commands:
            data.append(text_vector(phrase))
            labels.append(EXPLORE if name == 'EXPLORE' else STOP)
            descriptions.append((name, phrase))
    return torch.stack(data), torch.tensor(labels, dtype=torch.long), descriptions


def language_metrics(model, phrases, device):
    xs, targets, descriptions = command_tensors(phrases)
    with torch.inference_mode():
        logits = model(xs.to(device))
        probs = torch.softmax(logits, dim=1).cpu()
        predicted = torch.argmax(probs, dim=1)
    details = []
    for j, (name, sentence) in enumerate(descriptions):
        details.append({
            'instruction': sentence,
            'expected_intent': name,
            'predicted_intent': 'EXPLORE' if int(predicted[j]) == EXPLORE else 'STOP',
            'probability_expected': round(float(probs[j, targets[j]]), 6),
            'correct': bool(predicted[j] == targets[j]),
        })
    return {
        'correct': int((predicted == targets).sum().item()),
        'total': len(targets),
        'accuracy': round(float((predicted == targets).float().mean().item()), 6),
        'details': details,
    }


def train_language(epochs=350, lr=0.012):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TaskLanguageBranch().to(device)
    xs, ys, _ = command_tensors(TRAIN_COMMANDS)
    xs, ys = xs.to(device), ys.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.002)
    best_state = None
    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(xs)
        loss = F.cross_entropy(output, ys)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError('Dil egitimi kaybi gecersiz')
        loss.backward()
        optimizer.step()
        if float(loss.item()) < best_loss:
            best_loss = float(loss.item())
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 75 == 0 or epoch == epochs:
            print('Dil epoch', epoch, '/', epochs, '| loss:', round(float(loss.item()), 5), flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, language_metrics(model, TRAIN_COMMANDS, device), language_metrics(model, HOLDOUT_COMMANDS, device)


def load_v4_expert(device):
    if not v4.MODEL_PATH.is_file():
        raise RuntimeError('V4 tek deneysel checkpoint bulunamadi: ' + str(v4.MODEL_PATH))
    ckpt = torch.load(v4.MODEL_PATH, map_location='cpu', weights_only=True)
    if ckpt.get('architecture') != 'FrozenV3+LidarResidual30' or ckpt.get('not_for_navigation') is not True:
        raise RuntimeError('Beklenmeyen V4 checkpoint veya hareket yetkisi')
    if ckpt.get('v4_parent_checkpoint_sha256') != sha256(base.INIT):
        raise RuntimeError('V4 baslangic agirliklari degismis')
    expert = LidarResidual(float(ckpt['prior_weight'])).to(device).eval()
    expert.load_state_dict(ckpt['model_state_dict'], strict=True)
    for parameter in expert.parameters():
        parameter.requires_grad = False
    return expert


def fuse(exploration_logits, task_logits):
    expert_probs = torch.softmax(exploration_logits, dim=-1)
    task_probs = torch.softmax(task_logits, dim=-1)
    if expert_probs.shape[-1] != 4 or task_probs.shape[-1] != 2:
        raise RuntimeError('Beklenmeyen eylem veya dil cikisi')
    mixed = expert_probs * task_probs[..., EXPLORE:EXPLORE+1]
    stop_extra = torch.zeros_like(mixed)
    stop_extra[..., 3] = task_probs[..., STOP]
    mixed = mixed + stop_extra
    return mixed / mixed.sum(dim=-1, keepdim=True)


def check_v4_dataset(language_model, device):
    rows, _, excluded = proto.select_candidates()
    if len(rows) != 30 or len({r['scene_family'] for r in rows}) != 8:
        raise RuntimeError('Beklenen 30 aday ve 8 aile yok')
    parent = base.make_model().to(device).eval()
    features = base.prepare_features(parent, rows, device)
    priors, _ = prepare_baseline(parent, features, device)
    expert = load_v4_expert(device)
    with torch.inference_mode():
        states = features['states'].to(device)
        explore_logits = expert(states, priors)
        explore_probs = torch.softmax(explore_logits, dim=1)
        labels = features['targets'].to(device)
        explore_text = text_vector('Enkaz alanını güvenli keşfet.').unsqueeze(0).to(device)
        stop_text = text_vector('Görevi durdur. İlerleme, sağa veya sola dönme.').unsqueeze(0).to(device)
        pred_explore = fuse(explore_logits, language_model(explore_text).expand(len(rows), -1)).argmax(dim=1)
        pred_stop = fuse(explore_logits, language_model(stop_text).expand(len(rows), -1)).argmax(dim=1)
        explore_match = int((pred_explore == labels).sum().item())
        stop_match = int((pred_stop == 3).sum().item())
        changed = int((pred_explore != pred_stop).sum().item())
    return {
        'observation_count': len(rows),
        'scene_family_count': 8,
        'excluded': dict(excluded),
        'explore_candidate_label_agreement': explore_match,
        'stop_command_outputs_stop': stop_match,
        'command_changed_action': changed,
        'baseline_expert_agreement': int((explore_probs.argmax(1) == labels).sum().item()),
        'warning': 'Ayni Gazebo sahnesindeki sentetik etiketlere dayanan offline kontrol; bagimsiz dunya testi degildir.',
    }


def mode_fit(epochs, lr):
    print('=== V5 GOREV KOSULLU DENEY ===', flush=True)
    print('DIL KOLU: OGRENILEN KEŞIF/DUR AYRIMI | HAREKET YOK', flush=True)
    if not v4.MODEL_PATH.is_file():
        raise RuntimeError('Once V4 tek aday modelinin mevcut olmasi gerekir')
    model, train, holdout = train_language(epochs, lr)
    device = next(model.parameters()).device
    print('Egitim komutlari:', train['correct'], '/', train['total'], flush=True)
    print('Eğitim disi komutlar:', holdout['correct'], '/', holdout['total'], flush=True)
    print('V4 ile donuk uzman birlesimi denetleniyor...', flush=True)
    combined = check_v4_dataset(model, device)
    print('Kesif aday uyumu:', combined['explore_candidate_label_agreement'], '/', combined['observation_count'], flush=True)
    print('DUR komutunda DUR:', combined['stop_command_outputs_stop'], '/', combined['observation_count'], flush=True)
    print('Komut degisince eylem degisimi:', combined['command_changed_action'], '/', combined['observation_count'], flush=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'architecture': 'RescueV5TaskConditionedFrozenV4_v1',
        'language_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        'v4_model_sha256': sha256(v4.MODEL_PATH),
        'v4_init_sha256': sha256(base.INIT),
        'intent_classes': ['EXPLORE', 'STOP'],
        'actions': list(ACTIONS),
        'trained_instruction_count': train['total'],
        'heldout_instruction_count': holdout['total'],
        'training_label_type': 'SYNTHETIC_TASK_CONTRAST',
        'experimental_only': True,
        'no_independent_world_test': True,
        'not_for_navigation': True,
        'no_ros_motion_publisher': True,
        'not_general_language_understanding': True,
    }
    torch.save(checkpoint, MODEL_PATH)
    report = {
        'schema': 'rescue_vla_v5_task_conditional_v1',
        'training_phrases': train,
        'heldout_phrases': holdout,
        'candidate_scene_checks': combined,
        'model_path': str(MODEL_PATH),
        'safety_verified': False,
        'experimental_only': True,
        'navigation_allowed': False,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('V5 dil modeli:', MODEL_PATH, flush=True)
    print('Rapor:', REPORT_PATH, flush=True)
    print('SONUC: V5 DENEYSEL / SADECE OFFLINE / ROBOTA BAGLANAMAZ', flush=True)


def mode_compare(instruction):
    if not MODEL_PATH.is_file():
        raise RuntimeError('V5 checkpoint yok, once --mode fit')
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('not_for_navigation') is not True or checkpoint.get('no_ros_motion_publisher') is not True:
        raise RuntimeError('Guvenlik metadatasi gecersiz')
    if checkpoint.get('v4_model_sha256') != sha256(v4.MODEL_PATH):
        raise RuntimeError('V4 kaynak agirliklari degismis')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    language = TaskLanguageBranch().to(device).eval()
    language.load_state_dict(checkpoint['language_state_dict'], strict=True)
    with torch.inference_mode():
        intent = torch.softmax(language(text_vector(instruction).unsqueeze(0).to(device)), dim=1)[0]
    print('=== V5 TURKCE GOREV YORUMU ===')
    print('Komut:', instruction)
    print('Kesfe devam olasiligi:', round(float(intent[EXPLORE]), 5))
    print('Dur olasiligi:', round(float(intent[STOP]), 5))
    print('Dil kolunun ham niyeti:', 'EXPLORE' if int(intent.argmax()) == EXPLORE else 'STOP')
    print('Guvenlik durumu: SADECE_KARAR / HAREKET_YOK / ONAYSIZ_MODEl')


def mode_observe(instruction, timeout):
    if not MODEL_PATH.is_file():
        raise RuntimeError('V5 checkpoint yok, once --mode fit')
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('not_for_navigation') is not True or checkpoint.get('no_ros_motion_publisher') is not True:
        raise RuntimeError('Hareket yetkisi yasagi kaybolmus')
    if checkpoint.get('v4_model_sha256') != sha256(v4.MODEL_PATH):
        raise RuntimeError('V4 checkpoint degismis')
    import cv2
    from PIL import Image
    from torchvision.models import MobileNet_V3_Small_Weights
    from rescue_vla_v4_veri_kaydet import get_snapshot
    from vla_pilot_v1 import encode_text
    snapshot = get_snapshot(timeout)
    if snapshot['receive_skew_ms'] > 80:
        raise RuntimeError('Kamera ve LiDAR zaman farki cok buyuk')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent = base.make_model().to(device).eval()
    expert = load_v4_expert(device)
    lang = TaskLanguageBranch().to(device).eval()
    lang.load_state_dict(checkpoint['language_state_dict'], strict=True)
    state = v4.build_live_state(snapshot).unsqueeze(0).to(device)
    image = Image.fromarray(cv2.cvtColor(snapshot['frame'], cv2.COLOR_BGR2RGB))
    preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    with torch.inference_mode():
        rgb_features = parent.policy.vision(preprocess(image).unsqueeze(0).to(device))
        tokens, length = encode_text(v4.INSTRUCTION)
        prior = parent.forward_features(rgb_features, tokens.unsqueeze(0).to(device), torch.tensor([length]), state)['action_logits']
        explore_logits = expert(state, prior)
        lang_logits = lang(text_vector(instruction).unsqueeze(0).to(device))
        probabilities = fuse(explore_logits, lang_logits)[0].cpu().tolist()
        lang_probs = torch.softmax(lang_logits, dim=1)[0].cpu().tolist()
    action = ACTIONS[int(np.argmax(probabilities))]
    report_folder = ROOT / 'runs/rescue_vla_v5/experimental' / ('observe_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    report_folder.mkdir(parents=True, exist_ok=False)
    report = {
        'instruction': instruction,
        'intent_probability_explore': float(lang_probs[0]),
        'intent_probability_stop': float(lang_probs[1]),
        'action_probabilities': dict(zip(ACTIONS, probabilities)),
        'raw_task_conditioned_action': action,
        'front_m': float(snapshot['front_m']),
        'left_m': float(snapshot['sectors']['SOL']['min_m']),
        'right_m': float(snapshot['sectors']['SAG']['min_m']),
        'movement_command_sent': False,
        'not_for_navigation': True,
        'experimental_only': True,
    }
    (report_folder / 'rapor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== V5 CANLI GOREV KOSULLU KARAR ===')
    print('Komut:', instruction)
    print('Kesfe devam:', round(float(lang_probs[0]), 5), '| Dur:', round(float(lang_probs[1]), 5))
    print('On:', round(report['front_m'], 3), '| Sol:', round(report['left_m'], 3), '| Sag:', round(report['right_m'], 3))
    for name, prob in zip(ACTIONS, probabilities):
        print(name + ':', round(float(prob), 5))
    print('Ham V5 karari:', action)
    print('Rapor:', report_folder / 'rapor.json')
    print('HAREKET YOK / NAVIGASYON YASAK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('fit', 'compare', 'observe'), required=True)
    parser.add_argument('--instruction', default='Görevi durdur. İlerleme, sağa veya sola dönme.')
    parser.add_argument('--epochs', type=int, default=350)
    parser.add_argument('--lr', type=float, default=0.012)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()
    if args.epochs < 20 or args.epochs > 1000 or not 0 < args.lr <= 0.05 or args.timeout <= 0:
        parser.error('Parametre araligi gecersiz')
    if not args.instruction.strip():
        parser.error('Turkce komut bos olamaz')
    if args.mode == 'fit':
        mode_fit(args.epochs, args.lr)
    elif args.mode == 'compare':
        mode_compare(args.instruction)
    else:
        mode_observe(args.instruction, args.timeout)


if __name__ == '__main__':
    main()
