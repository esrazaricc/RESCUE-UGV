import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path.home() / 'rescue_ugv'
OBS = ROOT / 'runs/rescue_vla_v4/observations'
OUTPUT = ROOT / 'runs/rescue_vla_v4/data_gate_v1'
SECTORS = ('ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON')
ACTIONS = ('ILERI', 'SOLA', 'SAGA', 'DUR')
SPLITS = ('train', 'val', 'test')


def valid_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def sector_vector(record):
    sectors = record.get('lidar_sectors') or {}
    laser = record.get('laser') or {}
    maximum = laser.get('range_max_m')
    if not valid_number(maximum) or maximum <= 0:
        raise ValueError('LIDAR_MENZILI_GECERSIZ')
    state = []
    for name in SECTORS:
        data = sectors.get(name) or {}
        min_dist = data.get('min_m')
        p10 = data.get('p10_m')
        valid = data.get('valid_beams')
        total = data.get('total_beams')
        if not all(valid_number(v) for v in (min_dist, p10, valid, total)):
            raise ValueError(f'{name}_OLCUM_EKSIK')
        if min_dist < 0 or p10 < 0 or min_dist > maximum or p10 > maximum or total <= 0 or valid < 0 or valid > total:
            raise ValueError(f'{name}_OLCUM_ARALIGI_GECERSIZ')
        state.extend((min_dist / maximum, p10 / maximum, valid / total))
    if len(state) != 27:
        raise ValueError('DURUM_BOYUTU_HATALI')
    return state


def scenario_reason(record):
    sectors = record.get('lidar_sectors') or {}
    def dist(key):
        return (sectors.get(key) or {}).get('min_m')
    front, left, right = dist('ON'), dist('SOL'), dist('SAG')
    if not all(valid_number(v) for v in (front, left, right)):
        return 'MESAFE_EKSIK'
    name = record.get('scenario')
    if name == 'on_acik_testi':
        return 'OK' if front >= 2.0 else 'YANLIS_SENARYO_ADI'
    if name == 'on_duvar_testi':
        return 'OK' if front < 1.6 else 'YANLIS_SENARYO_ADI'
    if name == 'on_kapali_sol_acik':
        return 'OK' if front < 1.8 and left - right >= 0.8 else 'SOL_ACIK_KOSULU_SAGLANMADI'
    if name == 'on_kapali_sag_acik':
        return 'OK' if front < 1.8 and right - left >= 0.8 else 'SAG_ACIK_KOSULU_SAGLANMADI'
    return 'BILINMEYEN_SENARYO'


def main():
    if not OBS.is_dir():
        raise SystemExit('HATA: Gozlem klasoru bulunamadi: ' + str(OBS))
    rows = []
    approved = []
    duplicates = defaultdict(list)
    for path in sorted(OBS.glob('*/observation.json')):
        problems = []
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, OSError) as exc:
            print('ATLANDI:', path, str(exc))
            continue
        ap = path.parent / 'annotation_candidate.json'
        try:
            annotation = json.loads(ap.read_text(encoding='utf-8')) if ap.is_file() else {}
        except (ValueError, OSError):
            annotation = {}
            problems.append('ANNOTASYON_DOSYASI_BOZUK')
        label = annotation.get('candidate_action_label', record.get('candidate_action_label'))
        split = annotation.get('dataset_split') or record.get('dataset_split')
        family = annotation.get('scene_family')
        accepted = annotation.get('approved_for_training') is True and annotation.get('annotation_state') == 'APPROVED'
        image_path = path.parent / record.get('image_file', 'camera.png')
        if not image_path.is_file():
            problems.append('GORUNTU_EKSIK')
            image_hash = None
        else:
            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if record.get('schema') != 'rescue_vla_v4_snapshot_v1':
            problems.append('SEMA_UYUSMAZLIGI')
        if not isinstance(record.get('instruction'), str) or not record['instruction'].strip():
            problems.append('KOMUT_EKSIK')
        if record.get('movement_command_sent') is not False:
            problems.append('HAREKET_KAYDI_INCELENMELI')
        skew = record.get('receive_skew_ms')
        if not valid_number(skew) or skew < 0 or skew > 350:
            problems.append('SENSOR_ZAMAN_FARKI')
        try:
            state = sector_vector(record)
        except ValueError as exc:
            state = None
            problems.append(str(exc))
        check = scenario_reason(record)
        if check != 'OK':
            problems.append(check)
        if label not in ACTIONS:
            problems.append('ETIKET_YOK_VEYA_GECERSIZ')
        if label in ('SOLA', 'SAGA') and not annotation.get('turn_safety_verified'):
            problems.append('DONUS_GUVENLIGI_ONAYSIZ')
        if label in ('SOLA', 'SAGA') and record.get('instruction', '').strip() == 'Onundeki alan uygunsa kisa mesafe ilerle ve dur.':
            problems.append('KOMUT_DONUS_ISTEMIYOR')
        if accepted and (split not in SPLITS or not isinstance(family, str) or not family.strip()):
            problems.append('SPLIT_VEYA_SAHNE_AILESI_EKSIK')
        if not accepted:
            problems.append('EGITIM_ONAYI_YOK')
        row = {
            'id': path.parent.name,
            'scenario': record.get('scenario', ''),
            'front_m': (record.get('lidar_sectors', {}).get('ON') or {}).get('min_m'),
            'left_m': (record.get('lidar_sectors', {}).get('SOL') or {}).get('min_m'),
            'right_m': (record.get('lidar_sectors', {}).get('SAG') or {}).get('min_m'),
            'candidate_action': label,
            'annotation_state': annotation.get('annotation_state', record.get('annotation_state', 'UNREVIEWED')),
            'approved': accepted,
            'dataset_split': split,
            'scene_family': family,
            'image_sha256': image_hash,
            'observation_path': str(path),
            'image_path': str(image_path),
            'issues': problems,
        }
        rows.append(row)
        if image_hash:
            duplicates[(image_hash, record.get('instruction'))].append(row)
        if accepted and not problems:
            approved.append((row, record, state))
    for group in duplicates.values():
        if len(group) < 2:
            continue
        families = {r['scene_family'] for r in group if r['scene_family']}
        splits = {r['dataset_split'] for r in group if r['dataset_split']}
        if len(families) > 1 or len(splits) > 1:
            for row in group:
                row['issues'].append('ES_RGB_FARKLI_SAHNE_VEYA_SPLIT')
    family_splits = defaultdict(set)
    for row in rows:
        if row['scene_family'] and row['dataset_split']:
            family_splits[row['scene_family']].add(row['dataset_split'])
    conflicting_families = {name for name, splits in family_splits.items() if len(splits) > 1}
    for row in rows:
        if row['scene_family'] in conflicting_families:
            row['issues'].append('SAHNE_AILESI_SPLIT_CAKISMASI')
    examples = defaultdict(list)
    for row in rows:
        if row['image_sha256']:
            examples[(row['image_sha256'], row['front_m'], row['left_m'], row['right_m'], row['candidate_action'])].append(row)
    for group in examples.values():
        if len(group) > 1:
            for row in group[1:]:
                row['issues'].append('ES_GORUNTU_VE_AYNI_LIDAR_TEKRAR_KAYIT')
    approved = [(row, record, state) for row, record, state in approved if not row['issues']]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / 'inceleme_listesi.csv'
    fields = ('id', 'scenario', 'front_m', 'left_m', 'right_m', 'candidate_action', 'annotation_state', 'approved', 'dataset_split', 'scene_family', 'observation_path', 'image_path', 'issues')
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '; '.join(row[k]) if k == 'issues' else row[k] for k in fields})
    split_counts = {name: dict(Counter(row['candidate_action'] for row, _, _ in approved if row['dataset_split'] == name)) for name in SPLITS}
    report = {
        'schema': 'rescue_vla_v4_data_gate_v1',
        'total_observations': len(rows),
        'approved_and_valid': len(approved),
        'counts_by_split': split_counts,
        'scene_family_split_conflicts': sorted(conflicting_families),
        'identical_rgb_groups': [{'ids': [r['id'] for r in group], 'lidar_distinct': len({(r['front_m'], r['left_m'], r['right_m']) for r in group}) > 1} for group in duplicates.values() if len(group) > 1],
        'blocked_rows': [{'id': r['id'], 'issues': r['issues']} for r in rows if r['issues']],
        'ready_for_training': False,
    }
    minimums = {'train': 10, 'val': 3, 'test': 3}
    report['minimum_per_action_per_split'] = minimums
    enough = all(all(split_counts[part].get(action, 0) >= minimum for action in ACTIONS) for part, minimum in minimums.items())
    train_families = {r['scene_family'] for r, _, _ in approved if r['dataset_split'] == 'train'}
    val_families = {r['scene_family'] for r, _, _ in approved if r['dataset_split'] == 'val'}
    test_families = {r['scene_family'] for r, _, _ in approved if r['dataset_split'] == 'test'}
    non_overlap = train_families.isdisjoint(val_families) and train_families.isdisjoint(test_families) and val_families.isdisjoint(test_families)
    report['ready_for_training'] = enough and non_overlap and not conflicting_families
    report_path = OUTPUT / 'rapor.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest_path = OUTPUT / 'onayli_manifest.jsonl'
    if approved:
        with manifest_path.open('w', encoding='utf-8') as f:
            for row, record, state in approved:
                line = {
                    'id': row['id'],
                    'image': row['image_path'],
                    'instruction': record['instruction'],
                    'state_v4_27': state,
                    'target_action': row['candidate_action'],
                    'scene_family': row['scene_family'],
                    'dataset_split': row['dataset_split'],
                }
                f.write(json.dumps(line, ensure_ascii=False) + '\n')
    elif manifest_path.exists():
        manifest_path.unlink()
    print('=== RESCUE-VLA V4 VERI KAPISI ===')
    print('Gozlem:', len(rows), '| Onayli ve gecerli:', len(approved))
    for name in SPLITS:
        print(name.upper() + ':', split_counts[name])
    print('Ayni RGB gruplari:', len(report['identical_rgb_groups']))
    print('Cakisan sahne aileleri:', len(conflicting_families))
    for row in rows:
        print(row['id'], '|', row['scenario'], '|', row['candidate_action'] or 'ETIKETSIZ', '|', ','.join(row['issues']) or 'KONTROLLER_OK')
    print('Egitime hazir:', 'EVET' if report['ready_for_training'] else 'HAYIR')
    print('Inceleme:', csv_path)
    print('Rapor:', report_path)
    print('Robot hareketi: YOK | Egitim: YOK | Etiket otomatik onayi: YOK')


if __name__ == '__main__':
    main()
