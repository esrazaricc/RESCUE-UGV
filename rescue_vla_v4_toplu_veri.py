import argparse
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE))
from rescue_vla_v4_veri_kaydet import get_snapshot

WORLD = 'rescue_disaster_world_v5'
OBS = BASE / 'runs/rescue_vla_v4/observations'
OUT = BASE / 'runs/rescue_vla_v4/batch_runs'
INSTRUCTION = 'Enkaz alanını güvenli keşfet. Önün açıksa ilerle; kapalıysa daha açık yana dön; önün ve iki yanın kapalıysa dur.'
SEQUENCES = (
    ('on_acik_testi', 'ILERI'),
    ('on_kapali_sol_acik', 'SOLA'),
    ('on_kapali_sag_acik', 'SAGA'),
    ('on_duvar_testi', 'DUR'),
)
MODEL_NAMES = ('rv4_data_front', 'rv4_data_left', 'rv4_data_right', 'rv4_data_far')
LEGACY_NAMES = (
    'vla_v4_sol_on_duvar', 'vla_v4_sol_sag_barikat',
    'vla_v4_sag_on_duvar', 'vla_v4_sag_sol_barikat',
)


def run(command, timeout=15):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'Komut basarisiz: {command[0]} ({exc})') from exc
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(f'Komut basarisiz: {command[0]}: {output[:500]}')
    return output


def service(kind, request, timeout=3000):
    uri, reqtype = {
        'create': (f'/world/{WORLD}/create', 'gz.msgs.EntityFactory'),
        'remove': (f'/world/{WORLD}/remove', 'gz.msgs.Entity'),
        'set_pose': (f'/world/{WORLD}/set_pose', 'gz.msgs.Pose'),
    }[kind]
    out = run(['gz', 'service', '-s', uri, '--reqtype', reqtype,
               '--reptype', 'gz.msgs.Boolean', '--timeout', str(timeout), '--req', request], timeout=12)
    if not re.search(r'\bdata:\s*true\b', out):
        raise RuntimeError(f'{kind} servisi basarisiz: {out[:500]}')
    return out


def pose():
    out = run(['gz', 'model', '-m', 'rescue_ugv', '--pose'])
    match = re.search(r'Pose\s*\[\s*XYZ\s*\(m\)\s*\].*?\[\s*RPY\s*\(rad\)\s*\]\s*:\s*\[([^\]]+)\]\s*\[([^\]]+)\]', out, re.S)
    if not match:
        raise RuntimeError('Robotun Gazebo konumu okunamadi: ' + out[:300])
    xyz = [float(v) for v in match.group(1).split()]
    rpy = [float(v) for v in match.group(2).split()]
    if len(xyz) != 3 or len(rpy) != 3:
        raise RuntimeError('Gazebo pose bicimi hatali')
    return (xyz[0], xyz[1], xyz[2], rpy[2])


def set_robot(x, y, yaw):
    request = (
        'name: "rescue_ugv", '
        f'position: {{x: {x:.6f}, y: {y:.6f}, z: 0.45}}, '
        f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.9f}, w: {math.cos(yaw / 2):.9f}}}'
    )
    service('set_pose', request)


def remove(name, known=None):
    if known is not None and name not in known:
        return
    service('remove', f'name: "{name}", type: 2')


def list_models():
    out = run(['gz', 'model', '--list'])
    return set(re.findall(r'^\s*-\s*(\S+)\s*$', out, re.M))


def remove_all():
    known = list_models()
    for name in MODEL_NAMES:
        if name in known:
            remove(name)


def model_xml(name, x, y, yaw, sx, sy, sz, color):
    return f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <pose>{x:.6f} {y:.6f} {sz / 2:.6f} 0 0 {yaw:.8f}</pose>
    <link name="body">
      <collision name="collision"><geometry><box><size>{sx:.5f} {sy:.5f} {sz:.5f}</size></box></geometry></collision>
      <visual name="visual"><geometry><box><size>{sx:.5f} {sy:.5f} {sz:.5f}</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
'''


def create_model(work, name, world_x, world_y, yaw, sx, sy, sz, color):
    xml = model_xml(name, world_x, world_y, yaw, sx, sy, sz, color)
    sdf = (work / (name + '.sdf')).resolve()
    sdf.write_text(xml, encoding='utf-8')
    service('create', f'sdf_filename: "{sdf}", name: "{name}"')


def point(x, y, yaw, fwd, lateral):
    return (x + fwd * math.cos(yaw) - lateral * math.sin(yaw),
            y + fwd * math.sin(yaw) + lateral * math.cos(yaw))


def install_scene(work, x, y, yaw, variant, label):
    remove_all()
    palette = ('0.55 0.31 0.22 1', '0.33 0.46 0.54 1', '0.52 0.44 0.28 1', '0.41 0.38 0.55 1')
    color = palette[variant % len(palette)]
    shift = (variant % 5 - 2) * 0.035
    front = 1.50 + shift
    side = 1.64 + (variant % 3 - 1) * 0.055
    if label != 'ILERI':
        xx, yy = point(x, y, yaw, front, 0.0)
        create_model(work, 'rv4_data_front', xx, yy, yaw,
                     0.38 + (variant % 4) * 0.025, 1.80 + (variant % 3) * 0.15, 1.40, color)
    if label in ('SAGA', 'DUR'):
        xx, yy = point(x, y, yaw, -0.05, side)
        create_model(work, 'rv4_data_left', xx, yy, yaw, 1.50, 0.40, 1.40, '0.25 0.36 0.58 1')
    if label in ('SOLA', 'DUR'):
        xx, yy = point(x, y, yaw, -0.05, -side)
        create_model(work, 'rv4_data_right', xx, yy, yaw, 1.50, 0.40, 1.40, '0.25 0.36 0.58 1')
    if label == 'ILERI':
        xx, yy = point(x, y, yaw, 3.6 + shift, 0.20 * ((variant % 3) - 1))
        create_model(work, 'rv4_data_far', xx, yy, yaw, 0.45, 0.75, 1.40, color)


def sector(scan, name):
    return (scan['sectors'].get(name) or {}).get('min_m')


def candidate_valid(scan, label):
    front = sector(scan, 'ON')
    left = sector(scan, 'SOL')
    right = sector(scan, 'SAG')
    if not all(isinstance(v, (float, int)) and math.isfinite(v) for v in (front, left, right)):
        return False, 'LIDAR_SEKTOR_EKSIK'
    if label == 'ILERI':
        return (front >= 2.5, 'ON_ACIK' if front >= 2.5 else 'ON_YETERINCE_ACIK_DEGIL')
    if label == 'DUR':
        valid = front < 1.6 and left < 2.2 and right < 2.2
        return valid, 'ON_VE_YANLAR_KAPALI' if valid else 'DUR_GEOMETRISI_UYUSMADI'
    if label == 'SOLA':
        valid = 0.95 <= front < 1.8 and left - right >= 0.8 and right >= 0.95
        return valid, 'SOL_ACIK_ADAY' if valid else 'SOL_GECIS_KOSULU_UYUSMADI'
    valid = 0.95 <= front < 1.8 and right - left >= 0.8 and left >= 0.95
    return valid, 'SAG_ACIK_ADAY' if valid else 'SAG_GECIS_KOSULU_UYUSMADI'


def write_capture(scan, scenario, label, family, pose_world, run_id, variant, reason):
    created = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = OBS / created
    folder.mkdir(parents=True, exist_ok=False)
    try:
        image_path = folder / 'camera.png'
        if not cv2.imwrite(str(image_path), scan['frame']):
            raise RuntimeError('Kamera PNG kaydedilemedi')
        record = {
            'schema': 'rescue_vla_v4_snapshot_v1',
            'created_utc': created,
            'scenario': scenario,
            'instruction': INSTRUCTION,
            'candidate_action_label': label,
            'annotation_state': 'UNREVIEWED',
            'annotation_note': 'Otomatik geometri adayi; egitim ve donus guvenligi onayi degildir',
            'image_file': 'camera.png',
            'image_width': int(scan['frame'].shape[1]),
            'image_height': int(scan['frame'].shape[0]),
            'image_encoding': scan['encoding'],
            'front_lidar_m': float(scan['front_m']),
            'lidar_sectors': scan['sectors'],
            'laser': scan['laser'],
            'odometry': scan['odom'],
            'receive_skew_ms': scan['receive_skew_ms'],
            'movement_command_sent': False,
            'robot_repositioned_using_gazebo_set_pose': True,
            'robot_world_pose': {'x': pose_world[0], 'y': pose_world[1], 'yaw_rad': pose_world[2]},
            'generation_batch_id': run_id,
            'dataset_split': None,
        }
        (folder / 'observation.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        annotation = {
            'candidate_action_label': label,
            'annotation_state': 'PROPOSED',
            'approved_for_training': False,
            'turn_safety_verified': False,
            'dataset_split': None,
            'scene_family': family,
            'annotation_note': 'Yalnizca Gazebo sensorune ve engel geometrisine dayali aday. Insan onayi ve 3D hareket/carpisma testi gerekli.',
            'teacher_source': 'gazebo_scenario_template_v1',
            'candidate_check': reason,
            'batch_id': run_id,
            'variant_id': variant,
        }
        (folder / 'annotation_candidate.json').write_text(json.dumps(annotation, ensure_ascii=False, indent=2), encoding='utf-8')
        return created
    except Exception:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
        raise


def contact_sheet(report, work):
    recorded = report['records']
    if not recorded:
        return None
    families = list(dict.fromkeys(row['family'] for row in recorded))
    index = {name: i for i, name in enumerate(families)}
    action_col = {label: i for i, (_, label) in enumerate(SEQUENCES)}
    w, h, header = 320, 240, 56
    sheet = np.full((len(families) * (h + header) + 42, 4 * w, 3), 235, dtype=np.uint8)
    for col, (_, action) in enumerate(SEQUENCES):
        cv2.putText(sheet, action, (col * w + 12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (28, 28, 28), 2, cv2.LINE_AA)
    for row in recorded:
        y0 = 42 + index[row['family']] * (h + header)
        x0 = action_col[row['candidate']] * w
        path = OBS / row['id']
        rgb = cv2.imread(str(path / 'camera.png'))
        if rgb is not None:
            sheet[y0 + header:y0 + header + h, x0:x0 + w] = cv2.resize(rgb, (w, h))
        record = json.loads((path / 'observation.json').read_text(encoding='utf-8'))
        scan = record['lidar_sectors']
        distances = [scan[key]['min_m'] for key in ('ON', 'SOL', 'SAG')]
        line = f'F{index[row["family"]] + 1:02d}  ON {distances[0]:.1f} SOL {distances[1]:.1f} SAG {distances[2]:.1f}'
        cv2.putText(sheet, line, (x0 + 5, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(sheet, row['id'][-15:], (x0 + 5, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (65, 65, 65), 1, cv2.LINE_AA)
    output = work / 'aday_goruntu_tablosu.png'
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError('Goruntu kontrol tablosu kaydedilemedi')
    return output


def planned_poses(families):
    if not (1 <= families <= 16):
        raise ValueError('Aile sayisi 1 ile 16 arasinda olmali')
    positions = []
    for idx in range(families):
        col = idx % 4
        row = idx // 4
        x = -4.65 + 0.34 * col
        y = -0.60 + 0.40 * row
        yaw = (-0.075, -0.025, 0.025, 0.075)[(idx * 3) % 4]
        positions.append((x, y, yaw))
    return positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--families', type=int, default=16)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--capture-timeout', type=float, default=15.0)
    args = parser.parse_args()
    positions = planned_poses(args.families)
    print('=== RESCUE-VLA V4 TOPLU GOZLEM ===', flush=True)
    print('Hedef:', len(positions) * len(SEQUENCES), 'aday gozlem | Robot tekerlek komutu YOK', flush=True)
    print('Gazebo set_pose ile robot konumu degisir; sonunda ilk konuma geri alinir.', flush=True)
    print('Etiket otomatik onayi YOK | Egitim YOK', flush=True)
    if not args.run:
        print('Yalnizca plan gosterildi. Baslatmak icin --run ekle.')
        return
    required = ('create', 'remove', 'set_pose')
    services = run(['gz', 'service', '-l'])
    for op in required:
        endpoint = f'/world/{WORLD}/{op}'
        if endpoint not in services:
            raise SystemExit('Gazebo servisi eksik: ' + endpoint)
    names = list_models()
    if 'rescue_ugv' not in names:
        raise SystemExit('Gazebo V5 dunyasinda rescue_ugv bulunamadi')
    original = pose()
    if not (-5.5 < original[0] < -2.5 and -2.0 < original[1] < 2.0):
        raise SystemExit('Robot beklenen test bolgesinde degil; orijinal konumu korumak icin islem iptal edildi')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = OUT / run_id
    folder.mkdir(parents=True, exist_ok=False)
    existing = names.intersection(LEGACY_NAMES)
    print('Mevcut gecici V4 engelleri kaldiriliyor:', sorted(existing), flush=True)
    report = {
        'schema': 'rescue_vla_v4_batch_capture_v1', 'batch_id': run_id,
        'world': WORLD, 'original_pose': list(original),
        'planned_families': args.families, 'planned_observations': args.families * 4,
        'records': [], 'skipped': [], 'robot_wheel_commands_sent': False,
        'auto_approved': False, 'restore_pose_ok': False,
    }
    try:
        for name in existing:
            remove(name)
        remove_all()
        for idx, (x, y, yaw) in enumerate(positions):
            family = f'{run_id}_pose_{idx:02d}'
            try:
                set_robot(x, y, yaw)
                time.sleep(0.8)
                actual = pose()
                if math.hypot(actual[0] - x, actual[1] - y) > 0.18 or abs(actual[3] - yaw) > 0.14:
                    raise RuntimeError(f'Gazebo konumu beklenen konumdan uzak: {actual}')
                remove_all()
                baseline = get_snapshot(args.capture_timeout)
                closest = min(float(v['min_m']) for v in baseline['sectors'].values() if v['min_m'] is not None)
                if closest < 1.05 or float(baseline['front_m']) < 2.5:
                    raise RuntimeError(f'Konum guvenli gorunmuyor; min={closest:.2f} on={baseline["front_m"]:.2f}')
            except Exception as exc:
                report['skipped'].append({'family': family, 'reason': 'BASELINE: ' + str(exc)})
                print(f'AILE {idx + 1}/{args.families} ATLANDI: {exc}', flush=True)
                continue
            print(f'AILE {idx + 1}/{args.families}: X={x:.2f}, Y={y:.2f}, yaw={math.degrees(yaw):.1f}', flush=True)
            for scenario, label in SEQUENCES:
                try:
                    install_scene(folder, x, y, yaw, idx, label)
                    time.sleep(0.8)
                    scan = get_snapshot(args.capture_timeout)
                    valid, reason = candidate_valid(scan, label)
                    if not valid:
                        report['skipped'].append({'family': family, 'scenario': scenario, 'reason': reason})
                        print('  ATLANDI:', label, reason, flush=True)
                        continue
                    record_id = write_capture(scan, scenario, label, family, (x, y, yaw), run_id, idx, reason)
                    report['records'].append({'id': record_id, 'family': family, 'scenario': scenario, 'candidate': label})
                    print('  KAYIT:', label, record_id, flush=True)
                except Exception as exc:
                    report['skipped'].append({'family': family, 'scenario': scenario, 'reason': str(exc)})
                    print('  HATA:', label, str(exc)[:250], flush=True)
        report['status'] = 'CAPTURE_COMPLETE'
    except KeyboardInterrupt:
        report['status'] = 'INTERRUPTED'
        print('Islem durduruldu; temizleme yapiliyor.', flush=True)
    except Exception as exc:
        report['status'] = 'FAILED'
        report['fatal_error'] = str(exc)
        print('Islem hatasi:', exc, flush=True)
    finally:
        try:
            remove_all()
        except Exception as exc:
            report['cleanup_error'] = str(exc)
            print('UYARI: Gecici engeller kaldirilamadi:', exc, flush=True)
        try:
            set_robot(original[0], original[1], original[3])
            time.sleep(0.5)
            actual = pose()
            report['restore_pose_ok'] = math.hypot(actual[0] - original[0], actual[1] - original[1]) < 0.20
            print('Robot eski konuma alindi:', report['restore_pose_ok'], flush=True)
        except Exception as exc:
            report['restore_error'] = str(exc)
            print('UYARI: Robot konumu geri alinamadi:', exc, flush=True)
        report['candidate_counts'] = dict(Counter(v['candidate'] for v in report['records']))
        report['recorded_total'] = len(report['records'])
        report['skipped_total'] = len(report['skipped'])
        try:
            sheet = contact_sheet(report, folder)
            if sheet is not None:
                report['contact_sheet_png'] = str(sheet)
                print('Gorsel inceleme tablosu:', sheet, flush=True)
        except Exception as exc:
            report['contact_sheet_error'] = str(exc)
            print('UYARI: Toplu gorsel olusturulamadi:', exc, flush=True)
        path = folder / 'batch_report.json'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('=== TOPLU KAYIT SONUCU ===', flush=True)
        print('Aday:', report['recorded_total'], '| Atlanan:', report['skipped_total'], flush=True)
        print('Eylemler:', report['candidate_counts'], flush=True)
        print('Onayli egitim verisi: 0 otomatik onay | Egitim: YOK', flush=True)
        print('Rapor:', path, flush=True)


if __name__ == '__main__':
    main()
