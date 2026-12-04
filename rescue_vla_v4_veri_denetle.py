import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SECTORS = ('ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON')
ACTIONS = {'ILERI', 'SOLA', 'SAGA', 'DUR'}


def finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def vec(record):
    sector_map = record.get('lidar_sectors') or {}
    limit = float((record.get('laser') or {}).get('range_max_m') or 12)
    if not finite(limit) or limit <= 0:
        limit = 12.0
    out = []
    for name in SECTORS:
        s = sector_map.get(name) or {}
        for attr in ('min_m', 'p10_m'):
            x = s.get(attr)
            out.append(min(max(float(x), 0.0), limit) / limit if finite(x) else 0.0)
        valid = s.get('valid_beams')
        total = s.get('total_beams')
        out.append(min(max(float(valid) / float(total), 0.0), 1.0) if finite(valid) and finite(total) and total > 0 else 0.0)
    return out


def validate_scenario(record):
    s = record.get('lidar_sectors') or {}
    def val(name):
        return (s.get(name) or {}).get('min_m')
    f, left, right = val('ON'), val('SOL'), val('SAG')
    if not all(finite(v) for v in (f, left, right)):
        return False, 'OLCUM_EKSIK'
    name = record.get('scenario', '')
    if name == 'on_acik_testi':
        return f >= 2.0, ('ON_ACIK' if f >= 2.0 else 'SENARYO_ADI_YANLIS_ON_KAPALI')
    if name == 'on_duvar_testi':
        return f < 1.6, ('ON_KAPALI' if f < 1.6 else 'SENARYO_ADI_YANLIS_ON_ACIK')
    if name == 'on_kapali_sol_acik':
        ok = f < 1.8 and left - right >= 0.8
        return ok, ('SOL_DAHA_ACIK' if ok else 'SOL_GECIS_DOGRULANMADI')
    if name == 'on_kapali_sag_acik':
        ok = f < 1.8 and right - left >= 0.8
        return ok, ('SAG_DAHA_ACIK' if ok else 'SAG_GECIS_DOGRULANMADI')
    return True, 'ADLANDIRILMAMIS_SENARYO'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='runs/rescue_vla_v4/observations')
    parser.add_argument('--output', default='runs/rescue_vla_v4/dataset_denetimi.json')
    args = parser.parse_args()
    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit('HATA: Kayit klasoru bulunamadi: ' + str(root))

    rows = []
    for p in sorted(root.glob('*/observation.json')):
        try:
            record = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError) as e:
            print('ATLANDI:', p, str(e))
            continue
        image = p.parent / record.get('image_file', 'camera.png')
        image_hash = hashlib.sha256(image.read_bytes()).hexdigest() if image.is_file() else None
        annotation_path = p.parent / 'annotation_candidate.json'
        annotation = json.loads(annotation_path.read_text(encoding='utf-8')) if annotation_path.is_file() else {}
        label = annotation.get('candidate_action_label') or record.get('candidate_action_label')
        approved = annotation.get('approved_for_training') is True and annotation.get('annotation_state') == 'APPROVED'
        valid, reason = validate_scenario(record)
        skew = record.get('receive_skew_ms')
        issues = []
        if not image_hash:
            issues.append('KAMERA_DOSYASI_YOK')
        if not valid:
            issues.append(reason)
        if not finite(skew) or skew > 350:
            issues.append('SENSOR_ZAMAN_FARKI')
        if record.get('movement_command_sent') is not False:
            issues.append('HAREKET_BILGISI_INCELENMELI')
        if label is not None and label not in ACTIONS:
            issues.append('GECERSIZ_EYLEM_ETIKETI')
        if label in ('SOLA', 'SAGA'):
            issues.append('DONUS_GUVENLIGI_KANITLANMALI')
        if not approved:
            issues.append('EGITIM_ONAYI_YOK')
        sectors = record.get('lidar_sectors') or {}
        def d(name):
            return (sectors.get(name) or {}).get('min_m')
        rows.append({
            'id': p.parent.name,
            'scenario': record.get('scenario'),
            'instruction': record.get('instruction'),
            'front_m': d('ON'),
            'left_m': d('SOL'),
            'right_m': d('SAG'),
            'candidate_label': label,
            'training_approved': approved,
            'scenario_check': reason,
            'image_sha256': image_hash,
            'image_path': str(image),
            'observation_path': str(p),
            'state_vector_v4_27': vec(record),
            'issues': issues,
        })

    by_hash = defaultdict(list)
    for row in rows:
        if row['image_sha256']:
            by_hash[(row['image_sha256'], row['instruction'])].append(row)
    paired = []
    for (_, instruction), group in by_hash.items():
        if len(group) < 2:
            continue
        different_lidar = len({tuple(round(x, 5) for x in r['state_vector_v4_27']) for r in group}) > 1
        paired.append({
            'ids': [r['id'] for r in group],
            'scenarios': [r['scenario'] for r in group],
            'identical_rgb': True,
            'same_instruction': True,
            'different_lidar': different_lidar,
            'note': 'Ayni RGB ile farkli LiDAR girdileri V4 icin yararli olabilir. Ancak ayni sahne ailesi egitim ve test arasinda bolunmemeli.'
        })

    result = {
        'schema': 'rescue_vla_v4_dataset_audit_v1',
        'model_trained': False,
        'auto_approved_labels': False,
        'records': rows,
        'identical_image_groups': paired,
        'summary': {
            'observations': len(rows),
            'candidate_labels': dict(Counter(str(r['candidate_label']) for r in rows)),
            'approved_for_training': sum(r['training_approved'] for r in rows),
            'scenario_mismatch': sum(not r['scenario_check'].startswith(('ON_ACIK', 'ON_KAPALI', 'SOL_DAHA_ACIK', 'SAG_DAHA_ACIK', 'ADLANDIRILMAMIS')) for r in rows),
            'state_dimensions': 27,
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

    print('=== RESCUE-VLA V4 VERI DENETIMI ===')
    print('Toplam gozlem:', len(rows))
    print('Onayli egitim ornegi:', result['summary']['approved_for_training'])
    print('Durum ozelligi:', 27, '(9 sektor x min/p10/gecerli isin orani)')
    for r in rows:
        print(f"{r['scenario']}: ON={r['front_m']} SOL={r['left_m']} SAG={r['right_m']} | aday={r['candidate_label']} | {r['scenario_check']}")
    print('Ayni RGB + ayni komut gruplari:', len(paired))
    for group in paired:
        print('  ', ', '.join(group['scenarios']), '| LiDAR farkli:', group['different_lidar'])
    print('V4 modeli EGITILMEDI. Hicbir etiket otomatik onaylanmadi.')
    print('RAPOR:', output.resolve())


if __name__ == '__main__':
    main()
