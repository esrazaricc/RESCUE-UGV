import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'scripts'))

import rescue_vla_v3 as v3
from rescue_vla_v4_baslangic import RescueVLAV4
from vla_pilot_v1 import ACTIONS, encode_goal, encode_text

V4 = BASE / 'runs/rescue_vla_v4'
OBS = V4 / 'observations'
INIT = V4 / 'model_init_v3_transfer.pt'
GATE = BASE / 'rescue_vla_v4_veri_kapisi.py'
REPORT = V4 / 'data_gate_v1/rapor.json'
MANIFEST = V4 / 'data_gate_v1/onayli_manifest.jsonl'
SEED = 42


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh_gate():
    if not GATE.is_file():
        raise RuntimeError('Veri kapisi bulunamadi: ' + str(GATE))
    result = subprocess.run([sys.executable, str(GATE)], text=True, capture_output=True, cwd=BASE)
    if result.returncode != 0:
        raise RuntimeError('Veri kapisi calismadi: ' + (result.stderr or result.stdout))
    if not REPORT.is_file():
        raise RuntimeError('Veri kapisi raporu yok')
    report = load_json(REPORT)
    print('Gozlem:', report['total_observations'])
    print('Onayli ve gecerli:', report['approved_and_valid'])
    print('Dagilim:', report['counts_by_split'])
    print('Egitime hazir:', 'EVET' if report['ready_for_training'] else 'HAYIR')
    if not report['ready_for_training']:
        tally = Counter(issue for row in report.get('blocked_rows', []) for issue in row['issues'])
        print('Baslica engeller:', dict(tally.most_common(6)))
    return report


def make_model():
    if not INIT.is_file():
        raise RuntimeError('V4 baslangic checkpoint bulunamadi: ' + str(INIT))
    ckpt = torch.load(INIT, map_location='cpu', weights_only=True)
    if ckpt.get('architecture') != 'RescueVLAV4':
        raise RuntimeError('Checkpoint V4 mimarisine ait degil')
    if ckpt.get('training_completed') is not False:
        raise RuntimeError('Beklenen baslangic checkpointi degil')
    if list(ckpt.get('actions', [])) != list(ACTIONS):
        raise RuntimeError('Eylem sirasi uyusmuyor')
    original = v3.mobilenet_v3_small
    try:
        v3.mobilenet_v3_small = lambda weights=None: mobilenet_v3_small(weights=None)
        base = v3.RescueVLAV3()
    finally:
        v3.mobilenet_v3_small = original
    model = RescueVLAV4(base)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    return model


def read_manifest():
    if not MANIFEST.is_file():
        raise RuntimeError('Onayli manifest bulunamadi')
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise RuntimeError('Manifest bos')
    families = {'train': set(), 'val': set(), 'test': set()}
    for row in rows:
        split = row.get('dataset_split')
        label = row.get('target_action')
        family = row.get('scene_family')
        if split not in families or label not in ACTIONS or not isinstance(family, str) or not family:
            raise RuntimeError('Manifest etiket/split/sahne alani gecersiz')
        families[split].add(family)
    if any(families[a] & families[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise RuntimeError('Veri sizintisi: sahne aileleri bolunmus')
    return rows


def prepare_features(model, rows, device):
    preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    vision, tokens, lengths, states, targets, stops, splits = [], [], [], [], [], [], []
    model.policy.vision.to(device).eval()
    print('Gorsel ozellikler hazirlaniyor:', len(rows), 'ornek', flush=True)
    with torch.inference_mode():
        for idx, row in enumerate(rows, 1):
            sample_id = row['id']
            folder = OBS / sample_id
            record_path = folder / 'observation.json'
            if not record_path.is_file():
                raise RuntimeError('Gozlem bulunamadi: ' + sample_id)
            record = load_json(record_path)
            image_path = (folder / record.get('image_file', 'camera.png')).resolve()
            if image_path != Path(row['image']).resolve() or not image_path.is_file():
                raise RuntimeError('Goruntu uyusmazligi: ' + sample_id)
            if row['instruction'] != record['instruction']:
                raise RuntimeError('Komut uyusmazligi: ' + sample_id)
            sector = torch.tensor(row['state_v4_27'], dtype=torch.float32)
            if sector.shape != (27,) or not torch.isfinite(sector).all():
                raise RuntimeError('LiDAR vektoru gecersiz: ' + sample_id)
            front = float(record['front_lidar_m'])
            if not math.isfinite(front) or front < 0:
                raise RuntimeError('On LiDAR gecersiz: ' + sample_id)
            sample = {
                'observation': {'lidar_front_m': front},
                'goal_state': {'type': 'unspecified', 'target': None, 'progress': None}
            }
            base_state = encode_goal(sample)
            if base_state.shape != (8,):
                raise RuntimeError('V3 durum boyutu degisti')
            state = torch.cat((base_state.cpu().float(), sector), dim=0)
            text, length = encode_text(record['instruction'])
            if text.shape != (128,) or int(length) < 1:
                raise RuntimeError('Turkce komut kodlamasi hatali: ' + sample_id)
            with Image.open(image_path) as img:
                rgb = preprocess(img.convert('RGB')).unsqueeze(0).to(device)
            vector = model.policy.vision(rgb).squeeze(0).cpu()
            if vector.shape != (576,) or not torch.isfinite(vector).all():
                raise RuntimeError('Gorsel ozellik gecersiz: ' + sample_id)
            vision.append(vector)
            tokens.append(text.cpu().long())
            lengths.append(int(length))
            states.append(state)
            targets.append(ACTIONS.index(row['target_action']))
            stops.append(float(row['target_action'] == 'DUR'))
            splits.append(row['dataset_split'])
            if idx % 25 == 0 or idx == len(rows):
                print('Hazir:', idx, '/', len(rows), flush=True)
    model.policy.vision.cpu()
    return {
        'vision': torch.stack(vision),
        'tokens': torch.stack(tokens),
        'lengths': torch.tensor(lengths, dtype=torch.long),
        'states': torch.stack(states),
        'targets': torch.tensor(targets, dtype=torch.long),
        'stops': torch.tensor(stops, dtype=torch.float32).unsqueeze(1),
        'splits': splits,
    }


def subset(data, split):
    ids = [i for i, value in enumerate(data['splits']) if value == split]
    if not ids:
        raise RuntimeError('Bos split: ' + split)
    indices = torch.tensor(ids, dtype=torch.long)
    return TensorDataset(*(data[name][indices] for name in ('vision', 'tokens', 'lengths', 'states', 'targets', 'stops')))


def configure_trainable(model):
    for p in model.parameters():
        p.requires_grad = False
    for module in (model.policy.state_encoder, model.policy.fusion, model.policy.action_head, model.policy.stop_head):
        for p in module.parameters():
            p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def loss_functions(trainset, device):
    labels = trainset.tensors[4]
    counts = torch.bincount(labels, minlength=len(ACTIONS)).float()
    if bool((counts == 0).any()):
        raise RuntimeError('Egitim splitinde eksik eylem var')
    weights = (1 / counts.sqrt()).to(device)
    weights /= weights.mean()
    stop_count = float(trainset.tensors[5].sum().item())
    if stop_count <= 0 or stop_count >= len(trainset):
        raise RuntimeError('Durma ve hareket ornekleri dengelenemiyor')
    pos_weight = torch.tensor([(len(trainset) - stop_count) / stop_count], device=device)
    return nn.CrossEntropyLoss(weight=weights), nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def calculate(logits, stop_logits, targets, stop_targets):
    prob = torch.sigmoid(stop_logits).reshape(-1)
    pred = torch.where(prob >= 0.5, torch.full_like(targets, ACTIONS.index('DUR')), logits[:, :3].argmax(dim=1))
    raw = logits.argmax(dim=1)
    matrix = torch.zeros(len(ACTIONS), len(ACTIONS), dtype=torch.int64)
    for t, p in zip(targets.cpu().tolist(), pred.cpu().tolist()):
        matrix[t, p] += 1
    f1 = []
    recalls = {}
    for i, action in enumerate(ACTIONS):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum()) - tp
        fn = int(matrix[i, :].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        recalls[action] = round(recall, 5)
    return {
        'accuracy': round(float((pred == targets).float().mean()), 6),
        'raw_head_accuracy': round(float((raw == targets).float().mean()), 6),
        'macro_f1': round(sum(f1) / len(f1), 6),
        'recall_by_action': recalls,
        'confusion_matrix': matrix.tolist(),
        'support_by_action': dict(zip(ACTIONS, matrix.sum(dim=1).tolist())),
        'stop_recall': round(float(((prob >= 0.5) & (stop_targets.reshape(-1) >= 0.5)).sum() / max(1, int((stop_targets >= 0.5).sum()))), 6),
    }


def evaluate(model, dataset, device, zero_lidar=False):
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    all_logits, all_stops, all_y, all_stop_y = [], [], [], []
    with torch.inference_mode():
        for visual, tokens, lengths, states, targets, stop_targets in loader:
            states = states.clone()
            if zero_lidar:
                states[:, 8:] = 0
            result = model.forward_features(visual.to(device), tokens.to(device), lengths, states.to(device))
            all_logits.append(result['action_logits'].cpu())
            all_stops.append(result['stop_logits'].cpu())
            all_y.append(targets)
            all_stop_y.append(stop_targets)
    return calculate(torch.cat(all_logits), torch.cat(all_stops), torch.cat(all_y), torch.cat(all_stop_y))


def run_training(rows, args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = make_model()
    data = prepare_features(model, rows, device)
    train = subset(data, 'train')
    val = subset(data, 'val')
    test = subset(data, 'test')
    print('TRAIN / VAL / TEST:', len(train), len(val), len(test))
    print('Cihaz:', device)
    params = configure_trainable(model)
    model.to(device)
    action_loss, stop_loss = loss_functions(train, device)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.001)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(SEED))
    history = []
    best_score = -1
    best_val_loss = math.inf
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for visual, tokens, lengths, states, y, stop_y in loader:
            visual, tokens, states = visual.to(device), tokens.to(device), states.to(device)
            y, stop_y = y.to(device), stop_y.to(device)
            optimizer.zero_grad()
            result = model.forward_features(visual, tokens, lengths, states)
            loss = action_loss(result['action_logits'], y) + 0.6 * stop_loss(result['stop_logits'], stop_y)
            if not torch.isfinite(loss):
                raise RuntimeError('Egitim kaybi NaN/Inf oldu')
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        val_metric = evaluate(model, val, device)
        model.eval()
        val_losses = []
        with torch.inference_mode():
            for visual, tokens, lengths, states, y, stop_y in DataLoader(val, batch_size=32):
                result = model.forward_features(visual.to(device), tokens.to(device), lengths, states.to(device))
                l = action_loss(result['action_logits'], y.to(device)) + 0.6 * stop_loss(result['stop_logits'], stop_y.to(device))
                val_losses.append((float(l.item()), len(y)))
        val_loss = sum(x * n for x, n in val_losses) / len(val)
        row = {'epoch': epoch, 'train_loss': round(total_loss / len(train), 6), 'val_loss': round(val_loss, 6), 'val_macro_f1': val_metric['macro_f1'], 'val_accuracy': val_metric['accuracy']}
        history.append(row)
        improves = val_metric['macro_f1'] > best_score + 1e-6 or (abs(val_metric['macro_f1'] - best_score) < 1e-6 and val_loss < best_val_loss - 1e-6)
        if improves:
            best_score = val_metric['macro_f1']
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or improves:
            print(f"Epoch {epoch}/{args.epochs} | TrainLoss {row['train_loss']:.4f} | ValF1 {row['val_macro_f1']:.3f} | ValAcc {row['val_accuracy']:.3f}", flush=True)
        if epoch - best_epoch >= args.patience:
            print('Erken durdurma:', epoch)
            break
    if best_state is None:
        raise RuntimeError('Egitimde en iyi model secilemedi')
    model.load_state_dict(best_state, strict=True)
    normal_test = evaluate(model, test, device)
    zero_test = evaluate(model, test, device, zero_lidar=True)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = V4 / 'training' / ('run_' + run_id)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / 'rescue_vla_v4.pt'
    torch.save({
        'architecture': 'RescueVLAV4',
        'model_state_dict': best_state,
        'actions': list(ACTIONS),
        'state_features': 35,
        'state_order': 'V3_8_then_LiDAR_27',
        'lidar_sectors': ['ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON'],
        'lidar_features_per_sector': ['min_m', 'p10_m', 'valid_beam_ratio'],
        'stop_threshold': 0.5,
        'training_completed': True,
        'approved_dataset_only': True,
        'source_manifest_sha256': digest(MANIFEST),
        'source_init_sha256': digest(INIT),
        'best_epoch': best_epoch,
        'train_samples': len(train),
        'val_samples': len(val),
        'test_samples': len(test),
    }, checkpoint)
    metrics = {
        'schema': 'rescue_vla_v4_training_report_v1',
        'best_epoch': best_epoch,
        'train_samples': len(train),
        'val_samples': len(val),
        'test_samples': len(test),
        'test_normal': normal_test,
        'test_without_lidar_27': zero_test,
        'test_evaluated_once_after_selection': True,
        'real_robot_safety_verified': False,
        'victim_detection_evaluated': False,
    }
    (output / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== V4 EGITIM VE BAGIMSIZ TEST TAMAMLANDI ===')
    print('En iyi epoch:', best_epoch)
    print('Test accuracy:', normal_test['accuracy'])
    print('Test macro F1:', normal_test['macro_f1'])
    print('LiDAR sifirlaninca test accuracy:', zero_test['accuracy'])
    print('Model:', checkpoint)
    print('Rapor:', output / 'metrics.json')
    print('Robot hareketi: YOK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('status', 'train'), default='status')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.0004)
    parser.add_argument('--patience', type=int, default=10)
    args = parser.parse_args()
    if not (1 <= args.epochs <= 200) or not (1 <= args.batch <= 128) or args.lr <= 0 or not (2 <= args.patience <= 100):
        parser.error('Epoch/batch/ogrenme orani/patience degerleri gecersiz')
    print('=== RESCUE-VLA V4 EGITIM HATTI ===')
    print('Mod:', args.mode.upper(), '| Internet: YOK | Robot hareketi: YOK')
    report = refresh_gate()
    if args.mode == 'status':
        print('Durum incelendi. Model degistirilmedi.')
        return
    if not report['ready_for_training']:
        raise SystemExit('EGITIM ENGELLENDI: Onayli ve sahne bazinda ayrilmis veri esigi saglanmadi.')
    run_training(read_manifest(), args)


if __name__ == '__main__':
    main()
