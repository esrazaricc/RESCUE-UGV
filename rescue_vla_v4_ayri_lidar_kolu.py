import argparse
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rescue_vla_v4_egitim as base
import rescue_vla_v4_prototip_egitim as proto
from rescue_vla_v4_veri_kapisi import SECTORS

ACTIONS = ('ILERI', 'SOLA', 'SAGA', 'DUR')
LABEL_INDEX = {name: i for i, name in enumerate(ACTIONS)}
LEFT = LABEL_INDEX['SOLA']
RIGHT = LABEL_INDEX['SAGA']


class LidarResidual(nn.Module):
    def __init__(self, prior_weight=0.15):
        super().__init__()
        self.prior_weight = float(prior_weight)
        self.net = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    @staticmethod
    def lidar_input(states):
        if states.ndim != 2 or states.shape[1] != 35:
            raise RuntimeError('Beklenen durum girdisi: [N,35]')
        sectors = states[:, 8:].reshape(-1, 9, 3)
        front = sectors[:, 0, 0:1]
        left = sectors[:, 2, 0:1]
        right = sectors[:, 7, 0:1]
        clearance = torch.minimum(left, right)
        return torch.cat((states[:, 8:], front, left - right, clearance), dim=1)

    def forward(self, states, prior_logits):
        if prior_logits.ndim != 2 or prior_logits.shape[1] != 4:
            raise RuntimeError('Beklenen V3 oncelik logits: [N,4]')
        return self.net(self.lidar_input(states)) + self.prior_weight * prior_logits.detach()


def switch_lr(states):
    if tuple(SECTORS) != ('ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON'):
        raise RuntimeError('Sektor sirasi degismis')
    out = states.clone()
    original = states[:, 8:].reshape(-1, 9, 3)
    swapped = original.clone()
    for a, b in ((1, 8), (2, 7), (3, 6), (4, 5)):
        swapped[:, a] = original[:, b]
        swapped[:, b] = original[:, a]
    out[:, 8:] = swapped.reshape(-1, 27)
    return out


def pair_indices(rows, indices):
    found = defaultdict(dict)
    for i in indices:
        action = rows[i]['target_action']
        if action in ('SOLA', 'SAGA'):
            family = rows[i]['scene_family']
            if action in found[family]:
                raise RuntimeError('Tek ailede yinelenen yon: ' + family)
            found[family][action] = i
    return [(v['SOLA'], v['SAGA']) for _, v in sorted(found.items()) if set(v) == {'SOLA', 'SAGA'}]


def direction_loss(logits, index_list, pairs):
    positions = {idx: pos for pos, idx in enumerate(index_list)}
    penalties = []
    for li, ri in pairs:
        if li not in positions or ri not in positions:
            continue
        l = logits[positions[li], LEFT] - logits[positions[li], RIGHT]
        r = logits[positions[ri], RIGHT] - logits[positions[ri], LEFT]
        penalties.append(F.softplus(0.7 - l) + F.softplus(0.7 - r))
    return torch.stack(penalties).mean() if penalties else logits.sum() * 0


def evaluate_logits(logits, targets):
    predictions = logits.argmax(dim=1)
    matrix = torch.zeros(4, 4, dtype=torch.long)
    for y, p in zip(targets.cpu().tolist(), predictions.cpu().tolist()):
        matrix[y, p] += 1
    f1 = []
    recalls = {}
    for i, name in enumerate(ACTIONS):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum()) - tp
        fn = int(matrix[i, :].sum()) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        recalls[name] = round(rec, 5)
    return {
        'accuracy': round(float((predictions == targets).float().mean()), 6),
        'macro_f1': round(float(np.mean(f1)), 6),
        'recall_by_action': recalls,
        'confusion_matrix': matrix.tolist(),
        'support_by_action': {ACTIONS[i]: int(matrix[i].sum()) for i in range(4)},
    }


def prepare_baseline(model, features, device):
    model.to(device).eval()
    with torch.inference_mode():
        full = features['states'].to(device)
        visual = features['vision'].to(device)
        tokens = features['tokens'].to(device)
        lengths = features['lengths']
        original = model.forward_features(visual, tokens, lengths, full)['action_logits'].detach()
        no_all = full.clone()
        no_all[:, :2] = 0.0
        no_all[:, 8:] = 0.0
        ablated = model.forward_features(visual, tokens, lengths, no_all)['action_logits'].detach()
    return original, ablated


def train_fold(rows, states, prior, labels, train_ids, val_ids, args, device, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    expert = LidarResidual(args.prior_weight).to(device)
    optimizer = torch.optim.AdamW(expert.parameters(), lr=args.lr, weight_decay=0.001)
    class_counts = torch.bincount(labels[train_ids], minlength=4).float().to(device)
    if bool((class_counts == 0).any()):
        raise RuntimeError('Egitim ailesinde eksik eylem sinifi')
    class_weights = (1.0 / class_counts.sqrt())
    class_weights /= class_weights.mean()
    pairs = pair_indices(rows, train_ids)
    best = None
    best_epoch = 0
    best_selection = None
    for epoch in range(1, args.epochs + 1):
        expert.train()
        optimizer.zero_grad(set_to_none=True)
        logits = expert(states[train_ids], prior[train_ids])
        ce = F.cross_entropy(logits, labels[train_ids], weight=class_weights)
        paired = direction_loss(logits, train_ids, pairs)
        loss = ce + args.pair_weight * paired
        if not torch.isfinite(loss):
            raise RuntimeError('Egitim kaybi gecersiz')
        loss.backward()
        nn.utils.clip_grad_norm_(expert.parameters(), 2.0)
        optimizer.step()
        expert.eval()
        with torch.inference_mode():
            val_logits = expert(states[val_ids], prior[val_ids])
            val_loss = float(F.cross_entropy(val_logits, labels[val_ids]).item())
            val_acc = float((val_logits.argmax(dim=1) == labels[val_ids]).float().mean().item())
            val_pairs = pair_indices(rows, val_ids)
            val_pair_correct = 0
            for li, ri in val_pairs:
                ip = val_ids.index(li)
                jp = val_ids.index(ri)
                if val_logits[ip, LEFT] > val_logits[ip, RIGHT] and val_logits[jp, RIGHT] > val_logits[jp, LEFT]:
                    val_pair_correct += 1
            val_pair_acc = val_pair_correct / len(val_pairs) if val_pairs else 0
            score = (val_pair_acc, val_acc, -val_loss)
        if best_selection is None or score > best_selection:
            best_selection = score
            best = {name: tensor.detach().cpu().clone() for name, tensor in expert.state_dict().items()}
            best_epoch = epoch
        if epoch - best_epoch >= args.patience:
            break
    expert.load_state_dict(best)
    expert.to(device).eval()
    return expert, best_epoch, best_selection


def evaluate_variant(model, states, original_prior, zero_prior, ids, variant):
    x = states[ids].clone()
    prior = original_prior[ids]
    if variant == 'new27_zero':
        x[:, 8:] = 0
    elif variant == 'all_lidar_zero':
        x[:, :2] = 0
        x[:, 8:] = 0
        prior = zero_prior[ids]
    elif variant == 'left_right_swap':
        x = switch_lr(x)
    elif variant != 'full':
        raise ValueError(variant)
    with torch.inference_mode():
        return model(x, prior).cpu()


def main():
    parser = argparse.ArgumentParser(description='V4 ayrik LiDAR kolu, sahne disinda capraz degerlendirme; sadece deneysel')
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.006)
    parser.add_argument('--pair-weight', type=float, default=0.45)
    parser.add_argument('--prior-weight', type=float, default=0.15)
    args = parser.parse_args()
    if not (1 <= args.epochs <= 400 and 2 <= args.patience <= args.epochs and 0 < args.lr <= 0.05 and 0 <= args.pair_weight <= 10 and 0 <= args.prior_weight <= 1):
        parser.error('Egitim parametreleri gecersiz')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    print('=== V4 AYRI LIDAR KOLU | 8 AILE CAPRAZ DENEY ===', flush=True)
    print('ADAY ETIKET / INSAN ONAYI YOK / INTERNET YOK / ROBOT HAREKETI YOK', flush=True)
    rows, _, excluded = proto.select_candidates()
    if any(row['target_action'] not in ACTIONS for row in rows):
        raise RuntimeError('Eylem sirasi uyusmuyor')
    if len(rows) != 30:
        raise RuntimeError('Bu deney denetlenmis 30 kayit icin hazirlandi; bulunan: ' + str(len(rows)))
    families = sorted({row['scene_family'] for row in rows})
    if len(families) != 8:
        raise RuntimeError('Beklenen 8 konum ailesi bulunamadi: ' + str(len(families)))
    print('Aday:', len(rows), '| Aile:', len(families), '| Haric:', dict(excluded), flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Cihaz:', str(device), flush=True)
    parent = base.make_model()
    features = base.prepare_features(parent, rows, device)
    states = features['states'].to(device)
    labels = features['targets'].to(device)
    original_prior, zero_prior = prepare_baseline(parent, features, device)
    variants = ('full', 'new27_zero', 'all_lidar_zero', 'left_right_swap')
    collected = {name: {} for name in variants}
    baseline_outputs = {}
    fold_summaries = []
    fold_states = {}
    for fold, test_family in enumerate(families):
        val_family = families[(fold + 1) % len(families)]
        train_ids = [i for i, row in enumerate(rows) if row['scene_family'] not in (test_family, val_family)]
        val_ids = [i for i, row in enumerate(rows) if row['scene_family'] == val_family]
        test_ids = [i for i, row in enumerate(rows) if row['scene_family'] == test_family]
        assert set(train_ids).isdisjoint(val_ids + test_ids) and set(val_ids).isdisjoint(test_ids)
        model, best_epoch, score = train_fold(rows, states, original_prior, labels, train_ids, val_ids, args, device, 42 + fold)
        with torch.inference_mode():
            for name in variants:
                logits = evaluate_variant(model, states, original_prior, zero_prior, test_ids, name)
                for row_id, vector in zip(test_ids, logits):
                    collected[name][row_id] = vector
            for row_id in test_ids:
                baseline_outputs[row_id] = original_prior[row_id].detach().cpu()
        fold_summaries.append({
            'test_family': test_family,
            'val_family': val_family,
            'train': len(train_ids),
            'val': len(val_ids),
            'test': len(test_ids),
            'best_epoch': best_epoch,
            'validation_pair_accuracy': score[0],
            'validation_accuracy': round(score[1], 5),
        })
        fold_states[test_family] = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        test_pred = torch.stack([collected['full'][i] for i in test_ids]).argmax(1)
        test_acc = float((test_pred == labels[test_ids].cpu()).float().mean())
        print('AILE', fold + 1, '/ 8 | test=', test_family.split('_')[-1], '| adet=', len(test_ids), '| acc=', round(test_acc, 4), '| epoch=', best_epoch, flush=True)
    order = list(range(len(rows)))
    if any(set(collected[name]) != set(order) for name in variants) or set(baseline_outputs) != set(order):
        raise RuntimeError('Capraz degerlendirmede eksik veya yinelenen kayit var')
    y = labels.cpu()
    full_logits = torch.stack([collected['full'][i] for i in order])
    results = {name: evaluate_logits(torch.stack([collected[name][i] for i in order]), y) for name in variants}
    results['frozen_v3_v4_prior'] = evaluate_logits(torch.stack([baseline_outputs[i] for i in order]), y)
    pairs = pair_indices(rows, order)
    pairs_correct = 0
    pairs_ranked = 0
    swap_flips = 0
    per_pair = []
    swapped_logits = torch.stack([collected['left_right_swap'][i] for i in order])
    for li, ri in pairs:
        left_dec = ACTIONS[int(full_logits[li].argmax())]
        right_dec = ACTIONS[int(full_logits[ri].argmax())]
        pair_correct = left_dec == 'SOLA' and right_dec == 'SAGA'
        rank_correct = bool(full_logits[li, LEFT] > full_logits[li, RIGHT] and full_logits[ri, RIGHT] > full_logits[ri, LEFT])
        swapped_ok = bool(swapped_logits[li, RIGHT] > swapped_logits[li, LEFT] and swapped_logits[ri, LEFT] > swapped_logits[ri, RIGHT])
        pairs_correct += int(pair_correct)
        pairs_ranked += int(rank_correct)
        swap_flips += int(swapped_ok)
        per_pair.append({'family': rows[li]['scene_family'], 'left_prediction': left_dec, 'right_prediction': right_dec, 'both_selected_correct': pair_correct, 'both_direction_rank_correct': rank_correct, 'after_lr_swap_both_ranks_reversed': swapped_ok})
    all_prob = F.softmax(full_logits, dim=1)
    no27_logits = torch.stack([collected['new27_zero'][i] for i in order])
    noall_logits = torch.stack([collected['all_lidar_zero'][i] for i in order])
    max_new = float((all_prob - F.softmax(no27_logits, dim=1)).abs().max())
    max_all = float((all_prob - F.softmax(noall_logits, dim=1)).abs().max())
    run = datetime.now(timezone.utc).strftime('separate_lidar_cv_%Y%m%dT%H%M%SZ')
    out = base.V4 / 'experimental' / run
    out.mkdir(parents=True, exist_ok=False)
    rows_report = []
    for i, row in enumerate(rows):
        rows_report.append({'id': row['id'], 'family': row['scene_family'], 'true_candidate': row['target_action'], 'full_prediction': ACTIONS[int(full_logits[i].argmax())], 'no27_prediction': ACTIONS[int(no27_logits[i].argmax())], 'no_all_lidar_prediction': ACTIONS[int(noall_logits[i].argmax())], 'full_probabilities': [round(float(x), 6) for x in all_prob[i].tolist()]})
    report = {
        'schema': 'rescue_vla_v4_separate_lidar_crossval_v1',
        'source_batch_id': proto.BATCH_ID,
        'candidate_labels_only': True,
        'human_training_approval': False,
        'navigation_allowed': False,
        'independent_gazebo_world_test': False,
        'model_type': 'frozen_V3_RGB_language_prior_plus_trained_27_LiDAR_residual_head',
        'note': 'Tum etiketler tek Gazebo dunyasi sablonundan olusturulmustur; bu bir sentetik prototip testidir.',
        'validation_protocol': '8-fold leave-one-pose-family-out; every fold uses separate validation family',
        'counts': {'candidates': len(rows), 'families': len(families), 'excluded': dict(excluded), 'pairs': len(pairs)},
        'parameters': vars(args),
        'folds': fold_summaries,
        'metrics': results,
        'paired_directions': {'total': len(pairs), 'both_actions_correct': pairs_correct, 'both_rank_correct': pairs_ranked, 'both_rank_reversed_after_lr_swap': swap_flips, 'details': per_pair},
        'ablation': {'new27_zero': '27 yeni LiDAR ozelligi sifir; V3 on LiDAR ve oncelik korunur', 'all_lidar_zero': 'V3 ilk iki LiDAR ozelligi ve yeni 27 LiDAR ozelligi sifir, oncelik yeniden hesaplanir', 'left_right_swap': 'Yalnizca 27 LiDAR ozelliginin sag ve sol sektorleri yer degistirilir'},
        'probability_deltas': {'max_full_vs_new27_zero': round(max_new, 6), 'max_full_vs_all_lidar_zero': round(max_all, 6)},
        'predictions': rows_report,
    }
    (out / 'deney_raporu.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.save({'experimental_only': True, 'not_for_navigation': True, 'approved_dataset_only': False, 'architecture': 'FrozenV3+LidarResidual30', 'prior_weight': args.prior_weight, 'per_family_crossval_models': fold_states, 'no_single_deployment_model': True}, out / 'V4_SADECE_DENEYSEL_KULLANMA.pt')
    print('=== 8 AILELIK KONTROLLU TEST TAMAMLANDI ===')
    for name in ('full', 'new27_zero', 'all_lidar_zero', 'left_right_swap', 'frozen_v3_v4_prior'):
        print(name.upper(), '| Macro-F1:', results[name]['macro_f1'], '| Accuracy:', results[name]['accuracy'])
    print('SOLA/SAGA tam cift:', pairs_correct, '/', len(pairs))
    print('LiDAR sag/sol yer degistirme yon degisimi:', swap_flips, '/', len(pairs))
    print('Yeni27 sifir maksimum olasilik farki:', round(max_new, 6))
    print('RAPOR:', str(out / 'deney_raporu.json'))
    print('SADECE OFFLINE DENEY; VLA ILE GUVENLI HAREKET DOGRULANMADI')


if __name__ == '__main__':
    main()
