import argparse
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights

import rescue_vla_v4_egitim as base
import rescue_vla_v4_prototip_egitim as proto
from rescue_vla_v4_ayri_lidar_kolu import ACTIONS, LidarResidual, direction_loss, pair_indices, prepare_baseline
from rescue_vla_v4_veri_kapisi import sector_vector
from vla_pilot_v1 import encode_goal, encode_text

MODEL_PATH = base.V4 / 'experimental' / 'single_candidate_policy' / 'V4_ADAY_SADECE_KARAR.pt'
INSTRUCTION = 'Enkaz alanını güvenli keşfet. Önün açıksa ilerle; kapalıysa daha açık yana dön; önün ve iki yanın kapalıysa dur.'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_cv_report():
    candidates = sorted((base.V4 / 'experimental').glob('separate_lidar_cv_*/deney_raporu.json'))
    if not candidates:
        raise RuntimeError('8 ailelik capraz degerlendirme raporu bulunamadi')
    report = json.loads(candidates[-1].read_text(encoding='utf-8'))
    if report.get('schema') != 'rescue_vla_v4_separate_lidar_crossval_v1':
        raise RuntimeError('Capraz degerlendirme raporunun semasi beklenenden farkli')
    if report.get('counts', {}).get('candidates') != 30 or len(report.get('folds', [])) != 8:
        raise RuntimeError('Beklenen 30 adayli ve 8 aileli rapor degil')
    if report.get('candidate_labels_only') is not True or report.get('navigation_allowed') is not False:
        raise RuntimeError('Rapor guvenlik bayraklari beklenenden farkli')
    return candidates[-1], report


def do_fit():
    print('=== V4 TEK DENEYSEL POLITIKA EGITIMI ===', flush=True)
    print('ADAY ETIKETLER / ROBOT HAREKETI YOK / NAVIGASYON YASAK', flush=True)
    path, cv = find_cv_report()
    rows, _, excluded = proto.select_candidates()
    families = sorted({row['scene_family'] for row in rows})
    if len(rows) != 30 or len(families) != 8:
        raise RuntimeError('Beklenen 30 kayit ve 8 aile mevcut degil')
    if Counter(row['target_action'] for row in rows) != Counter({'ILERI': 6, 'SOLA': 8, 'SAGA': 8, 'DUR': 8}):
        raise RuntimeError('Aday eylem dagilimi degismis')
    hyper = cv['parameters']
    epochs = max(1, int(statistics.median(int(fold['best_epoch']) for fold in cv['folds'])))
    epochs = min(epochs, int(hyper['epochs']))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = base.make_model()
    features = base.prepare_features(model, rows, device)
    states = features['states'].to(device)
    labels = features['targets'].to(device)
    original_prior, _ = prepare_baseline(model, features, device)
    expert = LidarResidual(float(hyper['prior_weight'])).to(device)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=float(hyper['lr']), weight_decay=0.001)
    counts = torch.bincount(labels, minlength=4).float()
    weights = (1 / counts.sqrt()).to(device)
    weights /= weights.mean()
    ids = list(range(len(rows)))
    pairs = pair_indices(rows, ids)
    if len(pairs) != 8:
        raise RuntimeError('Sekiz SOLA/SAGA cifti bekleniyor')
    for epoch in range(1, epochs + 1):
        expert.train()
        optimizer.zero_grad(set_to_none=True)
        logits = expert(states, original_prior)
        loss = F.cross_entropy(logits, labels, weight=weights) + float(hyper['pair_weight']) * direction_loss(logits, ids, pairs)
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError('Egitim kaybi gecersiz')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expert.parameters(), 2.0)
        optimizer.step()
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print('Epoch:', epoch, '/', epochs, '| kayip:', round(float(loss.item()), 5), flush=True)
    expert.eval()
    with torch.inference_mode():
        final_logits = expert(states, original_prior)
        training_accuracy = float((final_logits.argmax(dim=1) == labels).float().mean().item())
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'architecture': 'FrozenV3+LidarResidual30',
        'model_state_dict': {k: v.detach().cpu() for k, v in expert.state_dict().items()},
        'actions': list(ACTIONS),
        'prior_weight': float(hyper['prior_weight']),
        'epochs': epochs,
        'training_sample_count': len(rows),
        'training_family_count': len(families),
        'training_accuracy': training_accuracy,
        'cross_validation_report_sha256': sha(path),
        'v4_parent_checkpoint_sha256': sha(base.INIT),
        'experimental_only': True,
        'approved_dataset_only': False,
        'not_for_navigation': True,
        'no_independent_world_test': True,
        'candidate_labels_only': True,
        'model_is_action_candidate_only': True,
    }
    torch.save(checkpoint, MODEL_PATH)
    result_path = MODEL_PATH.with_suffix('.json')
    report = {k: v for k, v in checkpoint.items() if k != 'model_state_dict'}
    report.update({'source_cv_report': str(path), 'excluded': dict(excluded), 'model_path': str(MODEL_PATH)})
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Egitim verisindeki dogruluk:', round(training_accuracy, 4), '| BAGIMSIZ TEST DEGIL', flush=True)
    print('Tek deneysel model:', MODEL_PATH, flush=True)
    print('SONUC: TEK_ADAY_MODEL_HAZIR_NAVIGASYON_YASAK', flush=True)


def build_live_state(snapshot):
    from rescue_vla_v4_veri_kaydet import SECTORS
    if not snapshot.get('sectors') or len(snapshot['sectors']) != len(SECTORS):
        raise RuntimeError('Dokuz LiDAR sektoru mevcut degil')
    record = {'lidar_sectors': snapshot['sectors'], 'laser': {'range_max_m': snapshot['laser']['range_max_m']}}
    vector = sector_vector(record)
    front = float(snapshot['front_m'])
    sector_front = float(snapshot['sectors']['ON']['min_m'])
    if not math.isfinite(front) or not math.isfinite(sector_front) or abs(front - sector_front) > 0.06:
        raise RuntimeError('On LiDAR olcumleri birbiriyle uyusmuyor')
    v3state = encode_goal({'observation': {'lidar_front_m': front}, 'goal_state': {'type': 'unspecified', 'target': None, 'progress': None}})
    full = torch.cat([v3state.cpu().float(), torch.tensor(vector, dtype=torch.float32)])
    if full.shape != (35,) or not bool(torch.isfinite(full).all()):
        raise RuntimeError('35 boyutlu durum girdisi gecersiz')
    return full


def command_gate(instruction):
    requested = ' '.join(instruction.strip().split())
    trained = ' '.join(INSTRUCTION.strip().split())
    if requested != trained:
        return 'DUR', 'EGITIM_DISI_TURKCE_KOMUT_GUVENLI_DUR'
    return None, 'EGITIMDEKI_TEK_KOMUT_ADAY_KARAR'


def do_observe(instruction, timeout):
    print('=== V4 TEK POLITIKA CANLI GOZLEM ===', flush=True)
    print('SADECE KARAR / ROS HAREKET YAYINCISI YOK / NAVIGASYON YASAK', flush=True)
    if not MODEL_PATH.is_file():
        raise RuntimeError('Tek politika modeli yok. Once --mode fit calistirilmali')
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != 'FrozenV3+LidarResidual30' or checkpoint.get('not_for_navigation') is not True:
        raise RuntimeError('Beklenmeyen model metadatasi')
    if checkpoint.get('v4_parent_checkpoint_sha256') != sha(base.INIT):
        raise RuntimeError('V4 baslangic checkpointi egitimden sonra degismis')
    from rescue_vla_v4_veri_kaydet import get_snapshot
    snapshot = get_snapshot(timeout)
    if snapshot['receive_skew_ms'] > 80:
        raise RuntimeError('Kamera ve LiDAR zaman farki 80 ms sinirini asiyor')
    state = build_live_state(snapshot)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent = base.make_model().to(device).eval()
    expert = LidarResidual(float(checkpoint['prior_weight'])).to(device).eval()
    expert.load_state_dict(checkpoint['model_state_dict'], strict=True)
    tokens, length = encode_text(instruction)
    image = Image.fromarray(cv2.cvtColor(snapshot['frame'], cv2.COLOR_BGR2RGB))
    preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    with torch.inference_mode():
        visual = parent.policy.vision(preprocess(image).unsqueeze(0).to(device))
        prior = parent.forward_features(visual, tokens.unsqueeze(0).to(device), torch.tensor([length], dtype=torch.long), state.unsqueeze(0).to(device))['action_logits']
        full_logits = expert(state.unsqueeze(0).to(device), prior)
        probs = torch.softmax(full_logits, dim=1)[0].cpu().tolist()
        action = ACTIONS[int(torch.argmax(full_logits).item())]
    output = base.V4 / 'experimental' / ('live_observe_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output / 'kamera.png'), snapshot['frame']):
        raise RuntimeError('Kamera kaydedilemedi')
    forced_action, gate_reason = command_gate(instruction)
    safe_action = forced_action if forced_action is not None else action
    report = {
        'model': str(MODEL_PATH),
        'instruction': instruction,
        'selected_candidate_action': action,
        'safe_command_action': safe_action,
        'command_gate_reason': gate_reason,
        'command_gate_is_external_safety_not_language_learning': True,
        'action_probabilities': {a: round(p, 6) for a, p in zip(ACTIONS, probs)},
        'front_m': snapshot['front_m'],
        'left_m': snapshot['sectors']['SOL']['min_m'],
        'right_m': snapshot['sectors']['SAG']['min_m'],
        'receive_skew_ms': snapshot['receive_skew_ms'],
        'state_features': state.tolist(),
        'movement_command_sent': False,
        'experimental_only': True,
        'not_for_navigation': True,
        'no_independent_world_test': True,
    }
    (output / 'rapor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('On:', round(report['front_m'], 3), '| Sol:', round(report['left_m'], 3), '| Sag:', round(report['right_m'], 3), flush=True)
    for a, p in zip(ACTIONS, probs):
        print(a + ':', round(float(p), 5), flush=True)
    print('V4 ham aday karari:', action, flush=True)
    print('Komut guvenlik kapisi:', gate_reason, flush=True)
    print('Guvenlik sonrasi karar:', safe_action, flush=True)
    print('Rapor:', output / 'rapor.json', flush=True)
    print('ROBOT HAREKETI: YOK', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('fit', 'observe'), required=True)
    parser.add_argument('--instruction', default=INSTRUCTION)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout pozitif olmali')
    if not args.instruction.strip():
        parser.error('--instruction bos olamaz')
    if args.mode == 'fit':
        do_fit()
    else:
        do_observe(args.instruction, args.timeout)


if __name__ == '__main__':
    main()
