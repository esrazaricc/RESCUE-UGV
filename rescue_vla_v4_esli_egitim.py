import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import rescue_vla_v4_egitim as base
import rescue_vla_v4_prototip_egitim as proto
from rescue_vla_v4_veri_kapisi import SECTORS

ACTIONS = tuple(proto.ACTIONS)
LEFT = ACTIONS.index('SOLA')
RIGHT = ACTIONS.index('SAGA')
BATCH_ID = proto.BATCH_ID


def paired_rows(rows):
    by_family = defaultdict(dict)
    for index, row in enumerate(rows):
        family = row['scene_family']
        label = row['target_action']
        if label in ('SOLA', 'SAGA'):
            if label in by_family[family]:
                raise RuntimeError('Bir ailede yinelenen yon etiketi var: ' + family)
            by_family[family][label] = index
    pairs = {'train': [], 'val': [], 'test': []}
    detail = []
    for family, values in sorted(by_family.items()):
        if set(values) != {'SOLA', 'SAGA'}:
            continue
        li, ri = values['SOLA'], values['SAGA']
        a, b = rows[li], rows[ri]
        if a['dataset_split'] != b['dataset_split']:
            raise RuntimeError('Ayni aile farkli veri bolumlerinde: ' + family)
        first = hashlib.sha256(Path(a['image']).read_bytes()).hexdigest()
        second = hashlib.sha256(Path(b['image']).read_bytes()).hexdigest()
        if first != second or a['instruction'] != b['instruction']:
            raise RuntimeError('Esli SOLA/SAGA girdileri ayni RGB ve komut degil: ' + family)
        if np.allclose(a['state_v4_27'], b['state_v4_27'], rtol=0, atol=1e-7):
            raise RuntimeError('Esli kayitlarda LiDAR farki yok: ' + family)
        pairs[a['dataset_split']].append((li, ri))
        detail.append({'scene_family': family, 'split': a['dataset_split'], 'sola_id': a['id'], 'saga_id': b['id'], 'same_rgb': True, 'same_instruction': True})
    if not all(pairs[split] for split in pairs):
        raise RuntimeError('TRAIN, VAL ve TEST bolumlerinin her birinde en az bir SOLA/SAGA cifti gerekli')
    return pairs, detail


def transformed(states, kind):
    x = states.clone()
    if kind == 'new27_zero':
        x[:, 8:] = 0
    elif kind == 'all_lidar_zero':
        x[:, :2] = 0
        x[:, 8:] = 0
    elif kind == 'left_right_swap':
        if tuple(SECTORS) != ('ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON'):
            raise RuntimeError('LiDAR sektor sirasi degismis')
        original = x[:, 8:].clone().reshape(-1, 9, 3)
        swapped = original.clone()
        for a, b in ((1, 8), (2, 7), (3, 6), (4, 5)):
            swapped[:, a] = original[:, b]
            swapped[:, b] = original[:, a]
        x[:, 8:] = swapped.reshape(-1, 27)
    elif kind != 'full':
        raise ValueError(kind)
    return x


def forward(model, features, indices, device, mode='full'):
    ix = torch.as_tensor(indices, dtype=torch.long)
    visual = features['vision'][ix].to(device)
    tokens = features['tokens'][ix].to(device)
    lengths = features['lengths'][ix]
    states = transformed(features['states'][ix], mode).to(device)
    return model.forward_features(visual, tokens, lengths, states)


def evaluate(model, features, split_indices, pairs, device, kind='full'):
    model.eval()
    with torch.inference_mode():
        out = forward(model, features, split_indices, device, kind)
        logits = out['action_logits'].cpu()
        stop_logits = out['stop_logits'].cpu()
        y = features['targets'][split_indices]
        stop_y = features['stops'][split_indices]
        metrics = base.calculate(logits, stop_logits, y, stop_y)
        rank = {idx: j for j, idx in enumerate(split_indices)}
        per_pair = []
        left_correct = 0
        right_correct = 0
        both = 0
        both_selected = 0
        selected = torch.where(torch.sigmoid(stop_logits.reshape(-1)) >= 0.5, torch.full((len(logits),), ACTIONS.index('DUR'), dtype=torch.long), logits[:, :3].argmax(dim=1))
        for li, ri in pairs:
            if li not in rank or ri not in rank:
                continue
            left_score = (logits[rank[li], LEFT] - logits[rank[li], RIGHT]).item()
            right_score = (logits[rank[ri], LEFT] - logits[rank[ri], RIGHT]).item()
            lc = left_score > 0
            rc = right_score < 0
            left_correct += int(lc)
            right_correct += int(rc)
            both += int(lc and rc)
            bc = int(selected[rank[li]]) == LEFT and int(selected[rank[ri]]) == RIGHT
            both_selected += int(bc)
            per_pair.append({'sola_id': li, 'saga_id': ri, 'left_score': round(left_score, 6), 'right_score': round(right_score, 6), 'score_gap': round(left_score - right_score, 6), 'both_rank_correct': bool(lc and rc), 'both_selected_correct': bool(bc), 'left_selected': ACTIONS[int(selected[rank[li]])], 'right_selected': ACTIONS[int(selected[rank[ri]])]})
        count = len(per_pair)
        metrics['direction_pairs'] = count
        metrics['pair_both_correct'] = both
        metrics['pair_accuracy'] = round(both / count, 6) if count else None
        metrics['pair_selected_action_accuracy'] = round(both_selected / count, 6) if count else None
        metrics['direction_correct'] = left_correct + right_correct
        metrics['direction_accuracy'] = round((left_correct + right_correct) / (2 * count), 6) if count else None
        metrics['pair_details'] = per_pair
        metrics['probabilities'] = F.softmax(logits, dim=1).tolist()
        metrics['sample_indices'] = list(split_indices)
        return metrics


def pair_loss(logits, train_indices, pairs, margin):
    rank = {idx: i for i, idx in enumerate(train_indices)}
    losses = []
    for li, ri in pairs:
        if li not in rank or ri not in rank:
            continue
        l = logits[rank[li], LEFT] - logits[rank[li], RIGHT]
        r = logits[rank[ri], LEFT] - logits[rank[ri], RIGHT]
        losses.append(F.softplus(margin - l) + F.softplus(margin + r))
    if not losses:
        raise RuntimeError('TRAIN icin esli kayit yok')
    return torch.stack(losses).mean()


def output_metrics(metrics):
    return {k: v for k, v in metrics.items() if k not in ('probabilities', 'sample_indices')}


def main():
    parser = argparse.ArgumentParser(description='Yalnizca onaysiz aday etiketli V4 offline esli egitim deneyi')
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--patience', type=int, default=18)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--pair-weight', type=float, default=1.0)
    parser.add_argument('--margin', type=float, default=0.75)
    args = parser.parse_args()
    if not (1 <= args.epochs <= 250 and 2 <= args.patience <= 100 and 0 < args.lr <= 0.01 and 0 <= args.pair_weight <= 10 and 0 < args.margin <= 5):
        parser.error('Egitim parametresi gecersiz')
    print('=== V4 ESLi LiDAR DENEYSEL EGITIM ===', flush=True)
    print('ADAY ETIKETLER / ONAYSIZ / HAREKET YOK / INTERNET YOK', flush=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    rows, counts, exclusions = proto.select_candidates()
    pairs, pair_info = paired_rows(rows)
    print('Kayit:', len(rows), '| Haric:', dict(exclusions), flush=True)
    print('Eylemler:', {k: dict(v) for k, v in counts.items()}, flush=True)
    print('Eslestirilmis SOLA/SAGA:', {k: len(v) for k, v in pairs.items()}, flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Cihaz:', device, flush=True)
    model = base.make_model()
    features = base.prepare_features(model, rows, device)
    splits = {part: [i for i, value in enumerate(features['splits']) if value == part] for part in ('train', 'val', 'test')}
    if not all(splits.values()):
        raise RuntimeError('Bos veri bolumu var')
    for split, pair_list in pairs.items():
        for li, ri in pair_list:
            if li not in splits[split] or ri not in splits[split]:
                raise RuntimeError('Aile bolumu uyusmazligi')
    original_lidar = model.policy.state_encoder[0].weight.detach().cpu()[:, 8:].clone()
    trainable = base.configure_trainable(model)
    model.to(device)
    full_train = base.subset(features, 'train')
    criterion, stop_criterion = base.loss_functions(full_train, device)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0001)
    test_before = evaluate(model, features, splits['test'], pairs['test'], device)
    history = []
    best_state = None
    best_selection = None
    best_epoch = 0
    train_indices = splits['train']
    y = features['targets'][train_indices].to(device)
    stop_y = features['stops'][train_indices].to(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = forward(model, features, train_indices, device)
        cls = criterion(out['action_logits'], y)
        stop = stop_criterion(out['stop_logits'], stop_y)
        paired = pair_loss(out['action_logits'], train_indices, pairs['train'], args.margin)
        loss = cls + 0.35 * stop + args.pair_weight * paired
        if not torch.isfinite(loss):
            raise RuntimeError('Egitim kaybi NaN/Inf')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        val = evaluate(model, features, splits['val'], pairs['val'], device)
        with torch.inference_mode():
            model.eval()
            vo = forward(model, features, splits['val'], device)
            val_loss = float(F.cross_entropy(vo['action_logits'], features['targets'][splits['val']].to(device)).item())
        score = (val['pair_accuracy'], val['macro_f1'], -val_loss)
        if best_selection is None or score > best_selection:
            best_selection = score
            best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            best_epoch = epoch
        history.append({'epoch': epoch, 'loss': round(float(loss.detach().cpu()), 6), 'ce': round(float(cls.detach().cpu()), 6), 'pair_loss': round(float(paired.detach().cpu()), 6), 'val_macro_f1': val['macro_f1'], 'val_pair_accuracy': val['pair_accuracy'], 'val_ce': round(val_loss, 6)})
        if epoch == 1 or epoch % 10 == 0:
            print('Epoch', epoch, '| loss', round(float(loss.detach().cpu()), 4), '| val F1', val['macro_f1'], '| val esli', val['pair_accuracy'], flush=True)
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise RuntimeError('Model secimi basarisiz')
    model.load_state_dict(best_state)
    model.eval()
    results = {}
    for split in ('train', 'val', 'test'):
        results[split] = {kind: evaluate(model, features, splits[split], pairs[split], device, kind) for kind in ('full', 'new27_zero', 'all_lidar_zero', 'left_right_swap')}
    full = results['test']['full']
    no_new = results['test']['new27_zero']
    no_all = results['test']['all_lidar_zero']
    p = np.array(full['probabilities'])
    q = np.array(no_new['probabilities'])
    r = np.array(no_all['probabilities'])
    delta_new = float(np.abs(p-q).max())
    delta_all = float(np.abs(p-r).max())
    final_lidar = model.policy.state_encoder[0].weight.detach().cpu()[:, 8:]
    lidar_weight_change = float((final_lidar-original_lidar).abs().max())
    out_dir = base.V4 / 'experimental' / datetime.now(timezone.utc).strftime('paired_lidar_%Y%m%dT%H%M%SZ')
    out_dir.mkdir(parents=True, exist_ok=False)
    ckpt = {'architecture':'RescueVLAV4', 'model_state_dict':best_state, 'actions':list(ACTIONS), 'training_completed':True, 'candidate_labels_only':True, 'approved_dataset_only':False, 'experimental_only':True, 'safety_verified':False, 'not_for_navigation':True, 'state_features':35, 'best_epoch':best_epoch, 'source_batch_id':BATCH_ID, 'training_objective':'CE+stop+SOLA_SAGA_pair_loss'}
    torch.save(ckpt, out_dir / 'V4_ESLI_DENEYSEL_ROBOTA_BAGLAMA.pt')
    report = {'schema':'rescue_vla_v4_paired_lidar_experiment_v1', 'source_batch_id':BATCH_ID, 'approved_dataset_only':False, 'experimental_only':True, 'safety_verified':False, 'not_for_navigation':True, 'same_world_nearby_pose_families':True, 'independent_world_test':False, 'sample_counts':{k:len(v) for k,v in splits.items()}, 'class_counts':{k:dict(v) for k,v in counts.items()}, 'excluded_counts':dict(exclusions), 'pair_counts':{k:len(v) for k,v in pairs.items()}, 'pair_rows':pair_info, 'best_epoch':best_epoch, 'baseline_test_before_training':output_metrics(test_before), 'metrics':{s:{k:output_metrics(v) for k,v in m.items()} for s,m in results.items()}, 'diagnostics':{'max_new_lidar_weight_change':lidar_weight_change, 'test_max_action_probability_delta_new27_zero':round(delta_new, 6), 'test_max_action_probability_delta_all_lidar_zero':round(delta_all, 6)}, 'ablation_definition':{'full':'V3_8 + LiDAR_27', 'new27_zero':'V3_8 intact; only last 27 zero', 'all_lidar_zero':'front_lidar_V3_0, validity_V3_1 and last 27 zero', 'left_right_swap':'swap sector trios 1-8, 2-7, 3-6, 4-5'}, 'pair_metric_definition':'pair_accuracy ham SOLA-SAGA logit siralamasidir; pair_selected_action_accuracy durma kafasi uygulandiktan sonraki eylem eslesmesidir.', 'warning':'Yalnizca tek V5 dunyasinin aday etiketleri, egitim onayi yok. VLA ile gercek robot hareketinde kullanma.'}
    (out_dir / 'deney_raporu.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'egitim_gecmisi.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=== ESLI V4 DENEY TAMAMLANDI ===')
    print('Best epoch:', best_epoch)
    print('TEST Macro-F1:', full['macro_f1'])
    print('TEST Sol/Sag ham logit siralamasi:', full['pair_accuracy'], '| gercek secilen eylem cifti:', full['pair_selected_action_accuracy'], '| cift sayisi:', full['direction_pairs'])
    print('TEST 27 LiDAR sifir F1:', no_new['macro_f1'], '| pair:', no_new['pair_accuracy'])
    print('TEST tum LiDAR sifir F1:', no_all['macro_f1'], '| pair:', no_all['pair_accuracy'])
    print('TEST sag/sol LiDAR yer degistirme pair:', results['test']['left_right_swap']['pair_accuracy'])
    print('Yeni LiDAR agirlik maksimum degisimi:', round(lidar_weight_change, 7))
    print('TEST yeni LiDAR kaldirilinca maksimum olasilik degisimi:', round(delta_new, 6))
    print('RAPOR:', out_dir / 'deney_raporu.json')
    print('BU MODEL DENEYSELDIR. ROBOTA BAGLANAMAZ.')


if __name__ == '__main__':
    main()
