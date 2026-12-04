import argparse
import hashlib
import json
import math
import time
import subprocess

import rclpy
from geometry_msgs.msg import Twist

from rescue_vla_ros_entegrasyon_v1 import GuardedRobot, watchdog_check, angular_distance
from rescue_vla_canli_karar_v1 import load_model as load_v3, infer as infer_v3
from rescue_vla_v4_veri_kaydet import get_sectors
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights

import rescue_vla_v4_egitim as base
import rescue_vla_v4_tek_politika as v4
import rescue_vla_v5_gorev_kosullu as v5
from rescue_vla_v4_ayri_lidar_kolu import ACTIONS
from rescue_vla_v4_veri_kaydet import get_snapshot
from rescue_vla_v5_ros_onkontrol import watchdog_graph
from vla_pilot_v1 import encode_text

ROOT = Path.home() / 'rescue_ugv'
COMMANDS = {
    'kesif': 'Enkaz alanını güvenli keşfet.',
    'dur': 'Görevi durdur. İlerleme, sağa veya sola dönme.',
}
MIN_GLOBAL_CLEARANCE = 0.944
MIN_FORWARD_CLEARANCE = 1.80
MAX_SENSOR_SKEW_MS = 80.0
MIN_VALID_FRACTION = 0.75
MIN_ACTION_CONFIDENCE = 0.70
MIN_EXPLORE_INTENT = 0.95


class ReadOnlyV5:
    def __init__(self):
        for path in (v5.MODEL_PATH, v4.MODEL_PATH, base.INIT):
            if not path.is_file():
                raise RuntimeError('Model dosyasi bulunamadi: ' + str(path))
        checkpoint = torch.load(v5.MODEL_PATH, map_location='cpu', weights_only=True)
        if checkpoint.get('architecture') != 'RescueV5TaskConditionedFrozenV4_v1':
            raise RuntimeError('Beklenmeyen V5 mimarisi')
        for key in ('not_for_navigation', 'experimental_only', 'no_ros_motion_publisher'):
            if checkpoint.get(key) is not True:
                raise RuntimeError('V5 deneysel guvenlik bayragi eksik: ' + key)
        if checkpoint.get('v4_model_sha256') != v5.sha256(v4.MODEL_PATH):
            raise RuntimeError('V4 checksum uyusmazligi')
        if checkpoint.get('v4_init_sha256') != v5.sha256(base.INIT):
            raise RuntimeError('V4 baslangic checksum uyusmazligi')
        self.checkpoint_sha256 = v5.sha256(v5.MODEL_PATH)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.parent = base.make_model().to(self.device).eval()
        self.expert = v5.load_v4_expert(self.device)
        self.language = v5.TaskLanguageBranch().to(self.device).eval()
        self.language.load_state_dict(checkpoint['language_state_dict'], strict=True)
        self.preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
        tokens, length = encode_text(v4.INSTRUCTION)
        self.tokens = tokens.unsqueeze(0).to(self.device)
        self.lengths = torch.tensor([length], dtype=torch.long)
        import os

        self.task_vectors = {
            name: v5.text_vector(command).unsqueeze(0).to(self.device)
            for name, command in COMMANDS.items()
        }

        self.user_command = os.environ.get(
            'RESCUE_VLA_COMMAND',
            COMMANDS['kesif']
        ).strip()

        supported = {
            'Enkaz alanını güvenli keşfet.',
            'Enkaz alanını keşfet.',
            'Enkaz alanında kazazede ara.',
            'Kazazedeyi bul.',
            'Güvenli şekilde keşfe devam et.'
        }

        if self.user_command not in supported:
            raise RuntimeError('DESTEKLENMEYEN_KESIF_KOMUTU')

        vector = v5.text_vector(
            self.user_command
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            intent = torch.softmax(self.language(vector), dim=1)[0]

        explore = float(intent[0].item())
        stop = float(intent[1].item())

        print('VLA_USER_COMMAND:', self.user_command, flush=True)
        print('VLA_LANGUAGE_INTENT:', {
            'explore': explore,
            'stop': stop
        }, flush=True)

        if not math.isfinite(explore) or not math.isfinite(stop):
            raise RuntimeError('VLA_DIL_CIKISI_GECERSIZ')

        if explore < 0.95 or stop > 0.05:
            raise RuntimeError('VLA_KOMUT_NIYETI_DOGRULANAMADI')

        self.task_vectors['kesif'] = vector

        print('VLA_USER_LANGUAGE_V1: AKTIF', flush=True)

    def predict(self, snapshot, task):
        state = v4.build_live_state(snapshot).unsqueeze(0).to(self.device)
        rgb = Image.fromarray(cv2.cvtColor(snapshot['frame'], cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            visual = self.parent.policy.vision(self.preprocess(rgb).unsqueeze(0).to(self.device))
            prior = self.parent.forward_features(visual, self.tokens, self.lengths, state)['action_logits']
            exploration = self.expert(state, prior)
            language_logits = self.language(self.task_vectors[task])
            action_probs = v5.fuse(exploration, language_logits)[0].detach().cpu().numpy()
            intent_probs = torch.softmax(language_logits, dim=1)[0].detach().cpu().numpy()
        if not np.isfinite(action_probs).all() or not np.isfinite(intent_probs).all():
            raise RuntimeError('Model olasiliklari sonlu degil')
        if len(action_probs) != 4 or len(intent_probs) != 2:
            raise RuntimeError('Model cikis boyutu gecersiz')
        idx = int(np.argmax(action_probs))
        return {
            'action': ACTIONS[idx],
            'confidence': float(action_probs[idx]),
            'action_probabilities': {name: float(value) for name, value in zip(ACTIONS, action_probs)},
            'intent_explore': float(intent_probs[0]),
            'intent_stop': float(intent_probs[1]),
        }


def evaluate_snapshot(
    snapshot, prediction, task, graph, *, sync_basis='arrival'
):
    result = {
        'proposed_action': prediction['action'],
        'gate_status': 'DUR',
        'gate_reason': 'BELIRSIZ',
        'motion_allowed': False,
        'motion_command_sent': False,
        'executed_action': None,
        'min_all_sectors_m': None,
        'min_forward_3sectors_m': None,
    }

    def deny(reason):
        result['gate_status'] = 'DUR'
        result['gate_reason'] = reason
        return result

    if sync_basis not in ('arrival', 'header'):
        return deny('SENSOR_SYNC_BASIS_GECERSIZ')

    sync_key = (
        'header_skew_ms'
        if sync_basis == 'header'
        else 'receive_skew_ms'
    )

    skew = float(snapshot.get(sync_key, float('nan')))

    result['sync_basis'] = sync_basis

    if not math.isfinite(skew) or not 0 <= skew <= MAX_SENSOR_SKEW_MS:
        return deny('SENSOR_ZAMAN_FARKI')
    sectors = snapshot.get('sectors')
    if not isinstance(sectors, dict) or len(sectors) != 9:
        return deny('LIDAR_SEKTOR_EKSIK')
    measurements = {}
    for name, sector in sectors.items():
        distance = sector.get('min_m')
        count = int(sector.get('valid_beams', 0))
        total = int(sector.get('total_beams', 0))
        if distance is None or not math.isfinite(float(distance)) or distance < 0 or total == 0 or count / total < MIN_VALID_FRACTION:
            return deny('LIDAR_VERISI_GECERSIZ_' + str(name))
        measurements[name] = float(distance)
    min_global = min(measurements.values())
    min_forward = min(measurements['ON'], measurements['SOL_ON'], measurements['SAG_ON'])
    result['min_all_sectors_m'] = round(min_global, 4)
    result['min_forward_3sectors_m'] = round(min_forward, 4)
    if min_global < MIN_GLOBAL_CLEARANCE:
        return deny('DAIRESEL_BOSLUK_YETERSIZ')
    if task == 'dur':
        return deny('TURKCE_DUR_GOREVI' if prediction['action'] == 'DUR' and prediction['intent_stop'] >= 0.95 else 'DUR_GOREVI_MODEL_CELISKISI')
    if prediction['intent_explore'] < MIN_EXPLORE_INTENT:
        return deny('GOREV_NIYETI_BELIRSIZ')
    if prediction['action'] == 'DUR':
        return deny('VLA_DUR_KARARI')
    if prediction['confidence'] < MIN_ACTION_CONFIDENCE:
        return deny('VLA_KARARI_DUSUK_GUVEN')
    if not graph.get('ready_graph_only', False):
        return deny('WATCHDOG_GRAFI_HAZIR_DEGIL')
    if prediction['action'] == 'ILERI' and min_forward < MIN_FORWARD_CLEARANCE:
        return deny('GENIS_ON_SEKTOR_YETERSIZ')
    if prediction['action'] in ('SOLA', 'SAGA'):
        result['gate_status'] = 'INCELEME_ADAYI'
        result['gate_reason'] = 'DONUS_3B_CARPIŞMA_DOGRULANMADI'
    else:
        result['gate_status'] = 'INCELEME_ADAYI'
        result['gate_reason'] = 'ILERI_KISA_ADIM_DOGRULAMASI_GEREKLI'
    return result


def run_mission(args):
    task = args.task
    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = ROOT / 'runs' / 'rescue_vla_v5' / 'mission_readonly' / now
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / 'gorev_raporu.json'
    report = {
        'schema': 'rescue_vla_v5_mission_readonly_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'task': task,
        'instruction': COMMANDS[task],
        'checkpoint_experimental': True,
        'navigation_allowed': False,
        'motion_publisher_created': False,
        'motion_command_sent': False,
        'victim_detector_integrated': False,
        'victim_found': None,
        'safety_verified': False,
        'steps_requested': args.steps,
        'steps': [],
        'termination': 'BASLAMADI',
    }
    print('=== V5 GOREV KONTROLCUSU | SADECE GOZLEM ===', flush=True)
    print('Gorev:', COMMANDS[task], flush=True)
    print('Hareket: KAPALI | Kazazede tespiti: HENUZ BAGLI DEGIL', flush=True)
    try:
        policy = ReadOnlyV5()
        report['v5_checkpoint_sha256'] = policy.checkpoint_sha256
        print('Model:', str(v5.MODEL_PATH), '| cihaz:', policy.device, flush=True)
        for step in range(1, args.steps + 1):
            snapshot = get_snapshot(args.timeout)
            prediction = policy.predict(snapshot, task)
            graph = watchdog_graph()
            gate = evaluate_snapshot(snapshot, prediction, task, graph)
            filename = 'kamera_' + str(step).zfill(2) + '.png'
            if not cv2.imwrite(str(output / filename), snapshot['frame']):
                raise RuntimeError('Kamera dosyasi kaydedilemedi')
            entry = {
                'step': step,
                'time_utc': datetime.now(timezone.utc).isoformat(),
                'image': filename,
                'camera_size': list(snapshot['frame'].shape),
                'sensor_skew_ms': snapshot['receive_skew_ms'],
                'front_m': float(snapshot['front_m']),
                'left_m': snapshot['sectors']['SOL']['min_m'],
                'right_m': snapshot['sectors']['SAG']['min_m'],
                'odometry': snapshot['odom'],
                'prediction': prediction,
                'watchdog_graph': graph,
                'gate': gate,
            }
            report['steps'].append(entry)
            print('ADIM', step, '| V5:', prediction['action'], '| guven:', round(prediction['confidence'], 4), '| on:', round(float(snapshot['front_m']), 3), '| guvenlik:', gate['gate_status'], '| neden:', gate['gate_reason'], flush=True)
            if gate['gate_status'] == 'DUR':
                report['termination'] = 'GUVENLI_DUR_' + gate['gate_reason']
                break
            if step == args.steps:
                report['termination'] = 'GOZLEM_SINIRINA_ULASILDI'
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        report['termination'] = 'KULLANICI_DURDURDU'
    except Exception as exc:
        report['termination'] = 'HATA_ILE_GUVENLI_DUR'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        print('HATA:', report['error'], flush=True)
    finally:
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('Gorev sonucu:', report['termination'], flush=True)
        print('Rapor:', report_path, flush=True)
        print('HAREKET GONDERILMEDI | NAVIGASYON YASAK', flush=True)
    return 0 if 'HATA' not in report['termination'] else 2



def gazebo_guard():
    process = subprocess.run(['gz', 'model', '-m', 'rescue_ugv', '--pose'], capture_output=True, text=True, timeout=8)
    if process.returncode != 0 or not process.stdout.strip():
        raise RuntimeError('Gazebo robot modeli dogrulanamadi, sim hareketi engellendi')
    return process.stdout.strip()


def current_snapshot(node):
    now = time.monotonic()
    keys = ('camera', 'scan', 'odom')
    if not node.sensor_fresh() or any(now - node.seen_at.get(k, 0.0) > 0.65 for k in keys):
        raise RuntimeError('Canli sensorler guncel degil')
    if max(node.seen_at[k] for k in keys) - min(node.seen_at[k] for k in keys) > 0.080:
        raise RuntimeError('Kamera, LiDAR ve odometri alimi 80 ms ustunde farkli')
    scan = node.scan_message
    if scan is None or len(scan.ranges) < 180:
        raise RuntimeError('360 derece LiDAR yok')
    sectors = get_sectors(scan)
    if len(sectors) != 9:
        raise RuntimeError('LiDAR sektorleri eksik')
    return {
        'frame': node.camera.copy(),
        'front_m': float(node.front),
        'odom': dict(node.odom),
        'sectors': sectors,
        'laser': {'range_max_m': float(scan.range_max)},
        'receive_skew_ms': 1000.0 * (max(node.seen_at[k] for k in keys) - min(node.seen_at[k] for k in keys)),
    }


def wait_snapshot(node, timeout, after=None):
    end = time.monotonic() + timeout
    while rclpy.ok() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.06)
        if not node.sensor_fresh():
            continue
        if after is not None and any(node.seen_at.get(k, 0) <= after.get(k, 0) for k in ('camera', 'scan', 'odom')):
            continue
        try:
            return current_snapshot(node)
        except RuntimeError:
            pass
    raise RuntimeError('Yeni ve eszamanli sensor gozlemi alinamadi')


def min_scan_clearance(node):
    scan = node.scan_message
    if scan is None or len(scan.ranges) < 180:
        return None
    ranges = np.asarray(scan.ranges, dtype=np.float64)
    if scan.range_max <= scan.range_min or scan.range_min <= 0:
        return None
    valid = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max))
    if int(np.count_nonzero(valid)) < max(180, int(0.85 * ranges.size)):
        return None
    values = np.where(np.isposinf(ranges[valid]), scan.range_max, ranges[valid])
    if values.size == 0 or np.any(~np.isfinite(values)):
        return None
    return float(np.min(values))


def micro_forward_sim(node, target=0.12):
    initial = dict(node.odom)
    started = time.monotonic()
    status = 'SURE_DOLDU'
    worst = float('inf')
    moved = 0.0
    try:
        while rclpy.ok() and time.monotonic() - started < 4.0:
            rclpy.spin_once(node, timeout_sec=0.045)
            if not node.sensor_fresh():
                status = 'SENSOR_ESKI'
                break
            if not watchdog_check(node):
                status = 'WATCHDOG_HATTI_DEGISTI'
                break
            clearance = min_scan_clearance(node)
            front = node.front_clearance()
            if clearance is None or front is None:
                status = 'LIDAR_GECERSIZ'
                break
            worst = min(worst, clearance)
            if clearance < 0.944 or front < 1.65:
                status = 'ENGEL_YAKIN'
                break
            pose = node.odom
            dx = pose['x'] - initial['x']
            dy = pose['y'] - initial['y']
            moved = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
            sideways = abs(-dx * math.sin(initial['yaw_rad']) + dy * math.cos(initial['yaw_rad']))
            drift = abs(math.degrees(angular_distance(pose['yaw_rad'], initial['yaw_rad'])))
            if moved >= target:
                status = 'HEDEF_MESAFE'
                break
            if moved < -0.015 or sideways > 0.05 or drift > 5.0:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if time.monotonic() - started > 2.5 and moved < 0.015:
                status = 'ILERI_HAREKET_YOK'
                break
            node.command(0.06)
    finally:
        node.emergency_stop()
    final = dict(node.odom) if node.odom else None
    if final:
        dx = final['x'] - initial['x']
        dy = final['y'] - initial['y']
        moved = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
    return {
        'status': status,
        'progress_m': round(moved, 4),
        'minimum_lidar_m': None if math.isinf(worst) else round(worst, 4),
        'initial_odom': initial,
        'final_odom': final,
    }


def sim_forward_safety_gate(snapshot, prediction, readonly_gate, graph_ok, node, global_clearance):
    reasons = []
    if prediction['action'] != 'ILERI':
        reasons.append('V5_ILERI_DEGIL')
    if prediction['confidence'] < 0.95 or prediction['intent_explore'] < 0.95:
        reasons.append('V5_GUVEN_VEYA_GOREV_YETERSIZ')
    if readonly_gate['gate_status'] != 'INCELEME_ADAYI':
        reasons.append('BAGIMSIZ_ONKONTROL_UYGUN_DEGIL')
    if not graph_ok or not watchdog_check(node):
        reasons.append('WATCHDOG_TEK_YOL_DEGIL')
    if global_clearance is None or global_clearance < 1.50:
        reasons.append('360_LIDAR_BOSLUK_YETERSIZ')
    if not math.isfinite(float(snapshot['front_m'])) or float(snapshot['front_m']) < 2.00:
        reasons.append('ON_LIDAR_YETERSIZ')
    sector_minimums = readonly_gate.get('min_forward_3sectors_m')
    if sector_minimums is None or sector_minimums < 2.00:
        reasons.append('GENIS_ON_LIDAR_YETERSIZ')
    if not node.sensor_fresh():
        reasons.append('SENSOR_GUNCEL_DEGIL')
    if any(not math.isfinite(float(snapshot['odom'].get(key, float('nan')))) for key in ('x', 'y', 'yaw_rad')):
        reasons.append('ODOMETRI_GECERSIZ')
    return {
        'scope': 'GAZEBO_TEK_MANUEL_MIKRO_ADIM',
        'motion_allowed': not reasons,
        'gate_status': 'SIM_ONKONTROL_UYGUN' if not reasons else 'DUR',
        'reasons': reasons,
        'minimum_360_lidar_m': global_clearance,
        'minimum_genis_on_m': sector_minimums,
        'v3_decision_used_as_veto': False,
        'full_navigation_approved': False,
        'gazebo_3d_collision_proven': False,
    }


def sahne_tutarliligi(eski, yeni):
    birinci = np.asarray(eski['frame'])
    ikinci = np.asarray(yeni['frame'])
    if birinci.shape != ikinci.shape:
        return False, {'neden': 'KAMERA_BOYUTU_DEGISTI'}
    fark = float(np.mean(cv2.absdiff(birinci, ikinci)))
    on_farki = abs(float(eski['front_m']) - float(yeni['front_m']))
    dx = float(eski['odom']['x']) - float(yeni['odom']['x'])
    dy = float(eski['odom']['y']) - float(yeni['odom']['y'])
    konum_farki = math.hypot(dx, dy)
    yon_farki = abs(math.degrees(angular_distance(float(eski['odom']['yaw_rad']), float(yeni['odom']['yaw_rad']))))
    sektor_farklari = []
    for isim in ('ON', 'SOL_ON', 'SOL', 'SOL_ARKA', 'ARKA_SOL', 'ARKA_SAG', 'SAG_ARKA', 'SAG', 'SAG_ON'):
        if isim not in eski['sectors'] or isim not in yeni['sectors']:
            return False, {'neden': 'LIDAR_SEKTOR_EKSIK'}
        bir = eski['sectors'][isim].get('min_m')
        iki = yeni['sectors'][isim].get('min_m')
        if bir is None or iki is None or not math.isfinite(float(bir)) or not math.isfinite(float(iki)):
            return False, {'neden': 'LIDAR_SEKTOR_GECERSIZ_' + isim}
        sektor_farklari.append(abs(float(bir) - float(iki)))
    metrics = {
        'ortalama_kamera_piksel_farki': round(fark, 5),
        'on_lidar_farki_m': round(on_farki, 5),
        'maks_sektor_farki_m': round(max(sektor_farklari), 5),
        'odometri_konum_farki_m': round(konum_farki, 5),
        'odometri_yon_farki_derece': round(yon_farki, 5),
    }
    gecerli = (fark <= 12.0 and on_farki <= 0.20 and max(sektor_farklari) <= 0.30
               and konum_farki <= 0.03 and yon_farki <= 3.0)
    return bool(gecerli), metrics


def run_sim_experiment(args):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / 'runs' / 'rescue_vla_v5' / 'sim_pilot' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    result_path = folder / 'gorev_raporu.json'
    result = {
        'schema': 'rescue_vla_v5_sim_manual_microstep_v3',
        'simulation_only': True,
        'not_validated_navigation': True,
        'checkpoint_experimental': True,
        'task': args.task,
        'motion_command_sent': False,
        'target_forward_step_m': 0.12,
        'maximum_steps': 1,
        'victim_detector_integrated': False,
        'steps': [],
        'termination': 'BASLAMADI',
    }
    node = None
    ros_started = False
    print('=== V5 GAZEBO MIKRO ADIM PILOTU V3 ===', flush=True)
    print('Yalnizca Gazebo | tek adim hedefi 0.12 m | hiz 0.06 m/s', flush=True)
    print('Model deneysel, navigasyon onaysiz. Guvenlik denetimi devre disi birakilmaz.', flush=True)
    try:
        if args.task != 'kesif' or args.steps != 1:
            raise RuntimeError('Hareket deneyi sadece kesif gorevinde tek mikro adim olabilir')
        result['gazebo_pose_output'] = gazebo_guard()
        policy = ReadOnlyV5()
        v3_model, v3_checkpoint = load_v3()
        rclpy.init()
        ros_started = True
        node = GuardedRobot(execute=True)
        original = wait_snapshot(node, args.timeout)
        seen_before_inference = dict(node.seen_at)
        started_inference = time.monotonic()
        prediction = policy.predict(original, args.task)
        v3_result = infer_v3(v3_model, v3_checkpoint, original['frame'], original['front_m'], 'Onundeki alan uygunsa kisa mesafe ilerle ve dur.')
        inference_seconds = round(time.monotonic() - started_inference, 4)
        print('V5:', prediction['action'], '| V3 tani:', v3_result['selected_action'], '| cikarsama:', inference_seconds, 's', flush=True)
        entry = {
            'step': 1,
            'v5_action': prediction['action'],
            'v5_confidence': prediction['confidence'],
            'v5_intent_explore': prediction['intent_explore'],
            'v3_action_diagnostic_only': v3_result['selected_action'],
            'v3_stop_probability_diagnostic_only': v3_result['stop_probability'],
            'inference_seconds': inference_seconds,
            'motion_sent': False,
            'odometry_before': original['odom'],
        }
        result['steps'].append(entry)
        if not cv2.imwrite(str(folder / 'kamera_01.png'), original['frame']):
            raise RuntimeError('Kamera resmi kaydedilemedi')
        fresh = wait_snapshot(node, min(args.timeout, 8.0), after=seen_before_inference)
        same, metrics = sahne_tutarliligi(original, fresh)
        entry['first_refresh_scene_check'] = metrics
        entry['first_refresh_sensor_skew_ms'] = fresh['receive_skew_ms']
        if not same:
            result['termination'] = 'HAREKET_ONCESI_SAHNE_DEGISTI'
            print('GUVENLI DUR: model karari sonrasinda sahne degisti', metrics, flush=True)
        else:
            graph_ok = watchdog_check(node)
            readonly_gate = evaluate_snapshot(fresh, prediction, args.task, {'ready_graph_only': graph_ok})
            clearance = min_scan_clearance(node)
            pilot_gate = sim_forward_safety_gate(fresh, prediction, readonly_gate, graph_ok, node, clearance)
            entry['front_m'] = fresh['front_m']
            entry['global_min_m'] = clearance
            entry['readonly_gate'] = readonly_gate
            entry['simulation_pilot_gate'] = pilot_gate
            print('YENI SENSOR | on:', round(fresh['front_m'], 3), '| yas farki:', round(fresh['receive_skew_ms'], 1), 'ms', flush=True)
            print('BAGIMSIZ SIM ONKONTROL:', pilot_gate['gate_status'], '| neden:', pilot_gate['reasons'], flush=True)
            if not pilot_gate['motion_allowed']:
                result['termination'] = 'HAREKET_ONAYLANMADI'
            else:
                second_seen = dict(node.seen_at)
                second = wait_snapshot(node, min(args.timeout, 5.0), after=second_seen)
                same_original, original_metrics = sahne_tutarliligi(original, second)
                same_recent, recent_metrics = sahne_tutarliligi(fresh, second)
                entry['final_refresh_scene_check'] = original_metrics
                entry['final_refresh_recent_check'] = recent_metrics
                if not same_original or not same_recent:
                    result['termination'] = 'HAREKET_ONCESI_SAHNE_DEGISTI'
                    print('GUVENLI DUR: son sensor kontrolunde sahne degisti', flush=True)
                else:
                    new_graph_ok = watchdog_check(node)
                    new_readonly_gate = evaluate_snapshot(second, prediction, args.task, {'ready_graph_only': new_graph_ok})
                    new_pilot_gate = sim_forward_safety_gate(second, prediction, new_readonly_gate, new_graph_ok, node, min_scan_clearance(node))
                    entry['final_simulation_pilot_gate'] = new_pilot_gate
                    if not new_pilot_gate['motion_allowed']:
                        result['termination'] = 'HAREKET_ONCESI_GUVENLIK_DEGISTI'
                        print('GUVENLI DUR: son onkontrol:', new_pilot_gate['reasons'], flush=True)
                    else:
                        entry['motion_sent'] = True
                        result['motion_command_sent'] = True
                        entry['motion'] = micro_forward_sim(node, target=0.12)
                        print('HAREKET:', entry['motion']['status'], '| ilerleme:', entry['motion']['progress_m'], 'm', flush=True)
                        if entry['motion']['status'] == 'HEDEF_MESAFE' and 0.09 <= entry['motion']['progress_m'] <= 0.16:
                            result['termination'] = 'TEK_MIKRO_ADIM_TAMAMLANDI'
                        else:
                            result['termination'] = 'HAREKET_DURDU_VEYA_SINIR_ASILDI'
    except KeyboardInterrupt:
        result['termination'] = 'KULLANICI_DURDURDU'
    except Exception as error:
        result['termination'] = 'GUVENLI_DUR_HATA'
        result['error'] = type(error).__name__ + ': ' + str(error)
        print('HATA:', result['error'], flush=True)
    finally:
        if node is not None:
            try:
                node.emergency_stop()
            finally:
                node.destroy_node()
        if ros_started and rclpy.ok():
            rclpy.shutdown()
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('SONUC:', result['termination'], flush=True)
        print('RAPOR:', result_path, flush=True)
    return 0 if result['termination'] in ('TEK_MIKRO_ADIM_TAMAMLANDI', 'HAREKET_ONAYLANMADI', 'HAREKET_ONCESI_SAHNE_DEGISTI') else 2


def main():
    parser = argparse.ArgumentParser(description='Rescue-VLA V5 deneysel sadece-okuma gorev kontrolcusu')
    parser.add_argument('--task', choices=tuple(COMMANDS), default='kesif')
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--timeout', type=float, default=20.0)
    parser.add_argument('--execute-sim', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.steps <= 10 or args.interval < 0 or not 0 < args.timeout <= 60:
        parser.error('steps:1..10, interval>=0, timeout:0..60 olmali')
    if args.execute_sim:
        if args.steps != 1:
            parser.error('Sim hareketi sadece tek adim icin')
        raise SystemExit(run_sim_experiment(args))
    raise SystemExit(run_mission(args))


if __name__ == '__main__':
    main()
