import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import rescue_vla_v4_egitim as base
from rescue_vla_v4_veri_kapisi import scenario_reason, sector_vector

ROOT = Path.home() / 'rescue_ugv'
V4 = ROOT / 'runs/rescue_vla_v4'
OBS = V4 / 'observations'
BATCH_ID = '20261121T170504_033645Z'
BATCH = V4 / 'batch_runs' / BATCH_ID / 'batch_report.json'
ACTIONS = ('ILERI', 'SOLA', 'SAGA', 'DUR')


def select_candidates():
    if not BATCH.is_file():
        raise RuntimeError('Toplu veri raporu bulunamadi: ' + str(BATCH))
    report = json.loads(BATCH.read_text(encoding='utf-8'))
    if report.get('batch_id') != BATCH_ID or report.get('recorded_total') != 46:
        raise RuntimeError('Beklenen 46 kayitlik toplu rapor degil')
    risky_families = {row['family'] for row in report['skipped'] if row.get('family')}
    items = []
    exclusions = Counter()
    for entry in report['records']:
        folder = OBS / entry['id']
        op = folder / 'observation.json'
        ap = folder / 'annotation_candidate.json'
        image = folder / 'camera.png'
        if not op.is_file() or not ap.is_file() or not image.is_file():
            exclusions['DOSYA_EKSIK'] += 1
            continue
        obs = json.loads(op.read_text(encoding='utf-8'))
        ann = json.loads(ap.read_text(encoding='utf-8'))
        family = ann.get('scene_family')
        action = ann.get('candidate_action_label')
        if family != entry.get('family') or action != entry.get('candidate') or action not in ACTIONS:
            exclusions['ETIKET_AILE_UYUSMAZLIGI'] += 1
            continue
        if family in risky_families:
            exclusions['SERVIS_ZAMAN_ASIMI_AILESI'] += 1
            continue
        skew = obs.get('receive_skew_ms')
        if not isinstance(skew, (int, float)) or not np.isfinite(skew) or skew > 80 or skew < 0:
            exclusions['SENSOR_ZAMAN_FARKI'] += 1
            continue
        if scenario_reason(obs) != 'OK':
            exclusions['SENARYO_KOSULU'] += 1
            continue
        try:
            state = sector_vector(obs)
        except ValueError:
            exclusions['LIDAR_DURUM_HATASI'] += 1
            continue
        if ann.get('approved_for_training') is True:
            exclusions['ZATEN_ONAYLI_AYRI_ISLEM'] += 1
            continue
        items.append({
            'id': entry['id'],
            'image': str(image.resolve()),
            'instruction': obs['instruction'],
            'state_v4_27': state,
            'target_action': action,
            'scene_family': family,
            'dataset_split': None,
        })
    families = defaultdict(list)
    for row in items:
        families[row['scene_family']].append(row)
    eligible = sorted(f for f, rows in families.items() if {r['target_action'] for r in rows} == set(ACTIONS))
    if len(eligible) < 3:
        raise RuntimeError('Gecerli dort eylemli uc farkli sahne ailesi bulunamadi')
    val_family = eligible[0]
    test_family = eligible[-1]
    for row in items:
        row['dataset_split'] = 'val' if row['scene_family'] == val_family else ('test' if row['scene_family'] == test_family else 'train')
    counts = {split: Counter(r['target_action'] for r in items if r['dataset_split'] == split) for split in ('train', 'val', 'test')}
    for split in counts:
        if set(counts[split]) != set(ACTIONS):
            raise RuntimeError('Eylem sinifi eksik: ' + split + ': ' + str(counts[split]))
    assert len({x['scene_family'] for x in items if x['dataset_split'] == 'train'} & {val_family, test_family}) == 0
    return items, counts, exclusions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.0004)
    parser.add_argument('--patience', type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100 or not 1 <= args.batch <= 128 or not 2 <= args.patience <= 30 or not 0 < args.lr < 0.1:
        parser.error('Egitim parametreleri gecersiz')
    print('=== V4 ADAY ETIKETLI PROTOTIP EGITIM ===', flush=True)
    print('DENEYSEL / ONAYSIZ / SADECE OFFLINE / HAREKET YOK', flush=True)
    rows, counts, excluded = select_candidates()
    print('Aday kayit:', len(rows), '| Dislanan:', dict(excluded), flush=True)
    print('Aile bazli dagilim:', {k: dict(v) for k, v in counts.items()}, flush=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = base.make_model()
    tensors = base.prepare_features(model, rows, device)
    train = base.subset(tensors, 'train')
    val = base.subset(tensors, 'val')
    test = base.subset(tensors, 'test')
    trainable = base.configure_trainable(model)
    model.to(device)
    action_loss, stop_loss = base.loss_functions(train, device)
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.001)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(42))
    best_f1, best_loss, best_epoch = -1.0, float('inf'), 0
    best_weights = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for visual, tokens, lengths, states, y, stop_y in loader:
            visual, tokens, states = visual.to(device), tokens.to(device), states.to(device)
            y, stop_y = y.to(device), stop_y.to(device)
            optim.zero_grad()
            result = model.forward_features(visual, tokens, lengths, states)
            loss = action_loss(result['action_logits'], y) + 0.6 * stop_loss(result['stop_logits'], stop_y)
            if not torch.isfinite(loss):
                raise RuntimeError('Egitim kaybi gecersiz')
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optim.step()
            loss_sum += float(loss.item()) * len(y)
        val_result = base.evaluate(model, val, device)
        vlosses = []
        model.eval()
        with torch.inference_mode():
            for visual, tokens, lengths, states, y, stop_y in DataLoader(val, batch_size=args.batch):
                output = model.forward_features(visual.to(device), tokens.to(device), lengths, states.to(device))
                loss = action_loss(output['action_logits'], y.to(device)) + 0.6 * stop_loss(output['stop_logits'], stop_y.to(device))
                vlosses.append(float(loss.item()) * len(y))
        vloss = sum(vlosses) / len(val)
        if val_result['macro_f1'] > best_f1 + 1e-6 or (abs(val_result['macro_f1'] - best_f1) < 1e-6 and vloss < best_loss):
            best_f1, best_loss, best_epoch = val_result['macro_f1'], vloss, epoch
            best_weights = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(train), 'val_loss': vloss, 'val_macro_f1': val_result['macro_f1']})
        if epoch == 1 or epoch % 5 == 0:
            print('Epoch', epoch, '/', args.epochs, '| Val Macro-F1', round(val_result['macro_f1'], 4), flush=True)
        if epoch - best_epoch >= args.patience:
            break
    if best_weights is None:
        raise RuntimeError('Model secimi basarisiz')
    model.load_state_dict(best_weights)
    with_lidar = base.evaluate(model, test, device)
    without_lidar = base.evaluate(model, test, device, zero_lidar=True)
    run_name = datetime.now(timezone.utc).strftime('candidate_only_%Y%m%dT%H%M%SZ')
    output = V4 / 'experimental' / run_name
    output.mkdir(parents=True, exist_ok=False)
    meta = {
        'architecture': 'RescueVLAV4',
        'model_state_dict': best_weights,
        'actions': list(ACTIONS),
        'training_completed': True,
        'approved_dataset_only': False,
        'experimental_only': True,
        'safety_verified': False,
        'not_for_navigation': True,
        'candidate_labels_only': True,
        'state_features': 35,
        'best_epoch': best_epoch,
        'train_samples': len(train),
        'val_samples': len(val),
        'test_samples': len(test),
    }
    torch.save(meta, output / 'V4_SADECE_DENEYSEL_KULLANMA.pt')
    results = {
        'schema': 'rescue_vla_v4_candidate_only_experiment_v1',
        'experimental_only': True,
        'safety_verified': False,
        'generalization_validated': False,
        'scene_disjoint_within_same_gazebo_world': True,
        'no_human_approved_labels': True,
        'samples': {'train': len(train), 'val': len(val), 'test': len(test)},
        'split_by_action': {k: dict(v) for k, v in counts.items()},
        'excluded_by_reason': dict(excluded),
        'test_with_lidar': with_lidar,
        'test_lidar_zeroed': without_lidar,
        'best_epoch': best_epoch,
        'warning': 'Bu model robot hareketine baglanamaz. Aday etiketli tek Gazebo dunyasi deneyi.',
    }
    (output / 'deney_raporu.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'deney_gecmisi.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== DENEY TAMAMLANDI ===')
    print('Test Macro-F1:', with_lidar['macro_f1'])
    print('LiDAR sifirken Macro-F1:', without_lidar['macro_f1'])
    print('Rapor:', output / 'deney_raporu.json')
    print('MODEL YALNIZCA DENEYSEL. ROBOT HAREKETI YOK.')


if __name__ == '__main__':
    main()
