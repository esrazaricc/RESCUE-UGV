import argparse
import json
import math
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import rclpy

from rescue_vla_ros_entegrasyon_v1 import GuardedRobot, watchdog_check
from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import (
    ReadOnlyV5,
    evaluate_snapshot,
    min_scan_clearance,
    micro_forward_sim,
    sahne_tutarliligi,
    sim_forward_safety_gate,
    wait_snapshot,
)
from rescue_vla_v5_cok_yonlu_pilot import micro_turn_sim, turn_precheck, strict_360_clearance
from rescue_vla_v4_donus_onkontrol import robot_bounds

WORLD = 'rescue_disaster_world_v5'
ROOT = Path.home() / 'rescue_ugv'
TARGET_MODEL = 'victim_dummy_01'


def gazebo_call(args, timeout=9):
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError('Gazebo komutu basarisiz: ' + ' '.join(args) + ' | ' + (result.stdout + result.stderr)[-400:])
    return result.stdout + result.stderr


def model_pose(name, retries=2):
    pattern = re.compile(r'Pose\s*\[\s*XYZ\s*\(m\)\s*\].*?\[\s*RPY\s*\(rad\)\s*\]\s*:\s*\[([^\]]+)\]\s*\[([^\]]+)\]', re.S)
    last_error = None
    for attempt in range(retries + 1):
        try:
            reply = gazebo_call(['gz', 'model', '-m', name, '--pose'])
            if re.search(r'(?m)^\s*-\s*Name:\s*' + re.escape(name) + r'\s*$', reply) is None:
                raise RuntimeError('Gazebo model adi dogrulanamadi: ' + name)
            match = pattern.search(reply)
            if match is None:
                raise RuntimeError('Gazebo model pozu okunamadi: ' + name)
            xyz = [float(v) for v in match.group(1).split()]
            rpy = [float(v) for v in match.group(2).split()]
            if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(x) for x in xyz + rpy):
                raise RuntimeError('Gecersiz Gazebo pozu: ' + name)
            return {'x': xyz[0], 'y': xyz[1], 'z': xyz[2], 'yaw_rad': rpy[2]}
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.4)
    raise RuntimeError('Gazebo poz sorgusu hatasi: ' + str(last_error))


def verify_one_world():
    text = gazebo_call(['gz', 'service', '-i', '-s', '/world/' + WORLD + '/set_pose'])
    addresses = re.findall(r'tcp://[^\s,]+', text)
    if len(addresses) != 1:
        raise RuntimeError('Gazebo ayni dunya icin tek sunucu degil: ' + str(len(addresses)))
    return model_pose('rescue_ugv')


def remove_old_trial_obstacles():
    models = gazebo_call(['gz', 'model', '--list'])
    unwanted = (
        'vla_v4_sol_on_duvar',
        'vla_v4_sol_sag_barikat',
        'vla_v4_sag_on_duvar',
        'vla_v4_sag_sol_barikat',
    )
    removed = []
    for name in unwanted:
        if not re.search(r'(?m)^\s*-\s*' + re.escape(name) + r'\s*$', models):
            continue
        response = gazebo_call([
            'gz', 'service', '-s', '/world/' + WORLD + '/remove',
            '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
            '--timeout', '5000', '--req', 'name: "' + name + '", type: 2',
        ], timeout=9)
        if 'data: true' not in response:
            raise RuntimeError('Gecici engel kaldirilamadi: ' + name + ' | ' + response[-250:])
        removed.append(name)
    if removed:
        time.sleep(0.25)
        remaining = gazebo_call(['gz', 'model', '--list'])
        if any(re.search(r'(?m)^\s*-\s*' + re.escape(name) + r'\s*$', remaining) for name in removed):
            raise RuntimeError('Gecici engellerden bazilari halen sahnede')
    return removed


def action_gate(node, snapshot, prediction):
    graph_ok = watchdog_check(node)
    readonly = evaluate_snapshot(snapshot, prediction, 'kesif', {'ready_graph_only': graph_ok})
    if prediction['action'] == 'ILERI':
        gate = sim_forward_safety_gate(snapshot, prediction, readonly, graph_ok, node, min_scan_clearance(node))
        return bool(gate['motion_allowed']), gate
    if prediction['action'] in ('SOLA', 'SAGA'):
        gate = turn_precheck(snapshot, prediction, node, graph_ok)
        return bool(gate['allowed']), gate
    return False, {'reasons': ['MODEL_DUR_VEYA_BILINMEYEN_EYLEM']}



def active_scan_precheck(node, snapshot, prediction, rejected_gate):
    reasons = []
    original_reasons = set(rejected_gate.get('reasons', []))
    action = prediction['action']
    readonly_reason = None
    if action in ('SOLA', 'SAGA'):
        permitted = {'MODEL_GUVENI_YETERSIZ', 'DONUS_YONU_ACIKLIK_KANITI_YETERSIZ'}
        if not original_reasons or not original_reasons.issubset(permitted):
            reasons.append('ASIL_KARARDA_TARAMAYLA_GIDERILEMEYEN_ENGEL')
    elif action == 'ILERI':
        permitted = {
            'V5_GUVEN_VEYA_GOREV_YETERSIZ',
            'BAGIMSIZ_ONKONTROL_UYGUN_DEGIL',
            'ON_LIDAR_YETERSIZ',
            'GENIS_ON_LIDAR_YETERSIZ',
        }
        if not original_reasons or not original_reasons.issubset(permitted):
            reasons.append('ASIL_KARARDA_TARAMAYLA_GIDERILEMEYEN_ENGEL')
        graph_ok = watchdog_check(node)
        readonly = evaluate_snapshot(snapshot, prediction, 'kesif', {'ready_graph_only': graph_ok})
        readonly_reason = readonly['gate_reason']
        if readonly_reason not in {
            'ILERI_KISA_ADIM_DOGRULAMASI_GEREKLI',
            'VLA_KARARI_DUSUK_GUVEN',
            'GENIS_ON_SEKTOR_YETERSIZ',
        }:
            reasons.append('BAGIMSIZ_KAPI_TARAMAYA_UYGUN_DEGIL_' + str(readonly_reason))
    else:
        reasons.append('DUR_VEYA_GECERSIZ_EYLEM_TARAMA_YAPILMAZ')
    if prediction.get('intent_explore', 0) < 0.95:
        reasons.append('KESIF_NIYETI_YETERSIZ')
    if not watchdog_check(node):
        reasons.append('WATCHDOG_TEK_YOL_DEGIL')
    if not node.sensor_fresh():
        reasons.append('SENSOR_GUNCEL_DEGIL')
    skew = float(snapshot.get('receive_skew_ms', float('nan')))
    if not math.isfinite(skew) or skew > 80.0:
        reasons.append('SENSOR_ZAMAN_FARKI')
    radius, offset, _ = robot_bounds()
    required = max(1.10, radius + offset + 0.25)
    closest = strict_360_clearance(node)
    if closest is None or closest < required:
        reasons.append('360_DERECE_BOSLUK_YETERSIZ')
    sectors = snapshot.get('sectors', {})
    values = {}
    for name in ('ON', 'SOL_ON', 'SOL', 'SAG_ON', 'SAG'):
        entry = sectors.get(name, {})
        try:
            value = float(entry['min_m'])
            valid = int(entry['valid_beams'])
            total = int(entry['total_beams'])
            if not math.isfinite(value) or value <= 0 or total <= 0 or valid / total < 0.90:
                raise ValueError(name)
            values[name] = value
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            reasons.append('SEKTOR_GECERSIZ_' + name)
    direction = None
    if 'SOL' in values and 'SAG' in values:
        difference = values['SAG'] - values['SOL']
        if abs(difference) < 1.20:
            reasons.append('ACIK_YON_FARKI_YETERSIZ')
        else:
            direction = 'SAGA' if difference > 0 else 'SOLA'
            if values['SAG' if direction == 'SAGA' else 'SOL'] < 2.0:
                reasons.append('SECILEN_TARAFTA_BOSLUK_YETERSIZ')
    else:
        reasons.append('YAN_LIDAR_KARSILASTIRILAMADI')
    return {
        'allowed': not reasons,
        'reasons': reasons,
        'kind': 'LIDAR_TEMELLI_AKTIF_GORUS_TARAMASI',
        'model_action': action,
        'scan_direction': direction,
        'readonly_gate_reason': readonly_reason,
        'model_prediction_overridden_for_navigation': False,
        'minimum_360_lidar_m': None if closest is None else round(closest, 4),
        'required_min_scan_m': round(required, 4),
        'left_m': values.get('SOL'),
        'right_m': values.get('SAG'),
        'max_rotation_deg': 10.0,
        'gazebo_only': True,
        'three_dimensional_collision_proven': False,
    }


def sim_distance(robot, dummy):
    return float(math.hypot(robot['x'] - dummy['x'], robot['y'] - dummy['y']))


def run(args):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / 'runs' / 'rescue_vla_v5' / 'search_mission' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    report_path = folder / 'gorev_raporu.json'
    report = {
        'schema': 'rescue_vla_v5_gazebo_experimental_search_v3',
        'world': WORLD,
        'mode': 'EXECUTE_SIM' if args.execute_sim else 'DRY_RUN',
        'experimental_checkpoint': True,
        'autonomous_navigation_validated': False,
        'victim_visual_detector_connected': False,
        'victim_found_by_camera': False,
        'active_perception_recovery_enabled': True,
        'forward_rejection_allows_safe_reobservation_only': True,
        'active_perception_is_not_vla_action': True,
        'ground_truth_used_only_for_evaluation': True,
        'action_limit': args.max_actions,
        'max_consecutive_recovery_scans': args.max_recovery_scans,
        'wall_time_limit_seconds': args.max_seconds,
        'actions': [],
        'termination': 'BASLAMADI',
    }
    node = None
    ros_started = False
    initial_pose = None
    dummy_pose = None
    consecutive_turns = 0
    consecutive_recovery_scans = 0
    previous_seen = None
    mission_start = time.monotonic()
    print('=== RESCUE V5 GAZEBO KESIF GOREVI ===', flush=True)
    print('MOD:', report['mode'], '| V5 karar + Watchdog + LiDAR + odometri', flush=True)
    print('KAZAZEDE GORSEL TESPITI YOK | Gercek robotta kullanilmaz', flush=True)
    try:
        initial_pose = verify_one_world()
        dummy_pose = model_pose(TARGET_MODEL)
        report['initial_robot_world_pose'] = initial_pose
        report['dummy_ground_truth_pose'] = dummy_pose
        report['starting_ground_truth_distance_m'] = round(sim_distance(initial_pose, dummy_pose), 3)
        print('Robot baslangic:', round(initial_pose['x'], 3), round(initial_pose['y'], 3), '| Dummy uzakligi:', report['starting_ground_truth_distance_m'], 'm', flush=True)
        if args.execute_sim:
            report['removed_temporary_models'] = remove_old_trial_obstacles()
            print('Gecici SOLA/SAGA test engelleri temizlendi:', report['removed_temporary_models'], flush=True)
        policy = ReadOnlyV5()
        rclpy.init()
        ros_started = True
        node = GuardedRobot(execute=args.execute_sim)
        if not args.execute_sim:
            snapshot = wait_snapshot(node, args.sensor_timeout)
            prediction = policy.predict(snapshot, 'kesif')
            refreshed = wait_snapshot(node, args.sensor_timeout, after=dict(node.seen_at))
            similar, comparison = sahne_tutarliligi(snapshot, refreshed)
            allowed, gate = action_gate(node, refreshed, prediction)
            report['dry_run'] = {'prediction': prediction, 'scene_consistent': similar, 'scene_difference': comparison, 'gate': gate, 'gate_allowed': allowed}
            report['termination'] = 'PLAN_UYGUN_HAREKET_YOK' if allowed and similar else 'PLAN_ENGELLENDI_HAREKET_YOK'
            print('V5:', prediction['action'], '| Emniyet:', allowed and similar, '| Hareket: YOK', flush=True)
            return
        for step in range(1, args.max_actions + 1):
            if time.monotonic() - mission_start > args.max_seconds:
                report['termination'] = 'GOREV_SURE_SINIRI'
                break
            original = wait_snapshot(node, args.sensor_timeout, after=previous_seen)
            before_infer = dict(node.seen_at)
            predicted = policy.predict(original, 'kesif')
            fresh = wait_snapshot(node, args.sensor_timeout, after=before_infer)
            consistent, difference = sahne_tutarliligi(original, fresh)
            entry = {
                'step': step,
                'model_action': predicted['action'],
                'model_confidence': round(predicted['confidence'], 6),
                'front_m': round(float(fresh['front_m']), 3),
                'left_m': fresh['sectors']['SOL']['min_m'],
                'right_m': fresh['sectors']['SAG']['min_m'],
                'odom_before': fresh['odom'],
                'scene_consistent': consistent,
                'scene_difference': difference,
            }
            report['actions'].append(entry)
            if not consistent:
                entry['reason'] = 'KARAR_SONRASI_SAHNE_DEGISTI'
                report['termination'] = 'SAHNE_TUTARSIZ_GUVENLI_DUR'
                break
            if predicted['action'] == 'DUR':
                entry['reason'] = 'V5_DUR'
                report['termination'] = 'V5_DUR_KARARI'
                break
            allowed, gate = action_gate(node, fresh, predicted)
            entry['gate'] = gate
            entry['readonly_gate'] = evaluate_snapshot(fresh, predicted, 'kesif', {'ready_graph_only': watchdog_check(node)})
            if not allowed:
                recovery = active_scan_precheck(node, fresh, predicted, gate)
                if consecutive_recovery_scans >= args.max_recovery_scans:
                    recovery['allowed'] = False
                    recovery['reasons'].append('AKTIF_TARAMA_SINIRINA_ULASILDI')
                entry['active_scan_gate'] = recovery
                if predicted['action'] == 'ILERI':
                    entry['forward_action_rejected_without_motion'] = True
                if not recovery['allowed']:
                    entry['reason'] = 'V5_KARARI_EMNIYETLE_CELISTI_KURTARMA_UYGUN_DEGIL'
                    report['termination'] = 'GUVENLIK_KAPISI_DURDURDU'
                    print('ADIM', step, '| V5:', predicted['action'], '| GUVENLIK RED:', gate.get('reasons', []), '| TARAMA RED:', recovery['reasons'], flush=True)
                    break
                scan_direction = recovery['scan_direction']
                scan_image = 'aktif_tarama_' + str(step).zfill(3) + '.png'
                if not cv2.imwrite(str(folder / scan_image), fresh['frame']):
                    raise RuntimeError('Aktif tarama oncesi kamera kaydedilemedi')
                entry['image'] = scan_image
                motion = micro_turn_sim(node, scan_direction, recovery['required_min_scan_m'])
                success = (motion['status'] == 'HEDEF_ACIYA_ULASILDI' and
                           10.0 <= motion['turn_deg'] <= 15.0 and motion['drift_m'] <= 0.06)
                entry['executed_action'] = scan_direction
                entry['action_origin'] = 'BAGIMSIZ_AKTIF_ALGI_TARAMASI_VLA_HAREKETI_DEGIL'
                entry['motion'] = motion
                entry['completed'] = bool(success)
                print('ADIM', step, '| V5:', predicted['action'], '| RET:', gate.get('reasons', []), '| AKTIF_TARAMA:', scan_direction, '|', motion['status'], flush=True)
                if not success:
                    report['termination'] = 'AKTIF_TARAMA_HAREKETI_BASARISIZ'
                    break
                consecutive_turns += 1
                consecutive_recovery_scans += 1
                if consecutive_turns >= args.max_consecutive_turns:
                    report['termination'] = 'AYNI_YERDE_DONME_SINIRI'
                    break
                previous_seen = dict(node.seen_at)
                continue
            if (step - 1) % args.photo_every == 0:
                filename = 'kamera_' + str(step).zfill(3) + '.png'
                if not cv2.imwrite(str(folder / filename), fresh['frame']):
                    raise RuntimeError('Kamera goruntusu yazilamadi')
                entry['image'] = filename
            if predicted['action'] == 'ILERI':
                motion = micro_forward_sim(node, target=0.12)
                completed = motion['status'] == 'HEDEF_MESAFE' and 0.09 <= motion['progress_m'] <= 0.16
                if completed:
                    consecutive_turns = 0
            else:
                motion = micro_turn_sim(node, predicted['action'], gate['required_min_scan_m'])
                completed = motion['status'] == 'HEDEF_ACIYA_ULASILDI' and 0 <= motion['turn_deg'] <= 15 and motion['drift_m'] <= 0.06
                if completed:
                    consecutive_turns += 1
            entry['motion'] = motion
            entry['executed_action'] = predicted['action']
            entry['action_origin'] = 'V5_KARARI_GUVENLIK_ONAYLI'
            entry['completed'] = bool(completed)
            if completed:
                consecutive_recovery_scans = 0
            print('ADIM', step, '|', predicted['action'], '|', motion['status'], '| on', entry['front_m'], 'm', flush=True)
            if not completed:
                report['termination'] = 'HAREKET_BASARISIZ_GUVENLI_DUR'
                break
            if consecutive_turns >= args.max_consecutive_turns:
                report['termination'] = 'AYNI_YERDE_DONME_SINIRI'
                break
            previous_seen = dict(node.seen_at)
            if step % 5 == 0 or step == args.max_actions:
                world_pose = model_pose('rescue_ugv')
                entry['robot_world_pose'] = world_pose
                distance_to_dummy = sim_distance(world_pose, dummy_pose)
                entry['simulation_ground_truth_distance_m'] = round(distance_to_dummy, 3)
                if sim_distance(world_pose, initial_pose) > args.max_radius:
                    report['termination'] = 'CALISMA_ALANI_SINIRI'
                    break
                if distance_to_dummy <= args.proximity_threshold:
                    report['termination'] = 'DUMMY_YAKINLIK_ESIGI_SIMULASYONDA'
                    report['victim_found_by_camera'] = False
                    break
        else:
            report['termination'] = 'GOREV_ADIM_SINIRI'
    except KeyboardInterrupt:
        report['termination'] = 'KULLANICI_DURDURDU'
    except Exception as exc:
        report['termination'] = 'HATA_GUVENLI_DUR'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        print('HATA:', report['error'], flush=True)
    finally:
        if node is not None:
            try:
                node.emergency_stop()
            finally:
                node.destroy_node()
        if ros_started and rclpy.ok():
            rclpy.shutdown()
        report['actions_executed'] = sum(bool(x.get('completed')) for x in report['actions'])
        report['vla_actions_executed'] = sum(bool(x.get('completed')) and x.get('action_origin') == 'V5_KARARI_GUVENLIK_ONAYLI' for x in report['actions'])
        report['active_perception_scans_executed'] = sum(bool(x.get('completed')) and x.get('action_origin') == 'BAGIMSIZ_AKTIF_ALGI_TARAMASI_VLA_HAREKETI_DEGIL' for x in report['actions'])
        report['total_duration_s'] = round(time.monotonic() - mission_start, 2)
        report['simulation_search_started'] = bool(args.execute_sim and report['actions_executed'])
        try:
            report['final_robot_world_pose'] = model_pose('rescue_ugv', retries=1)
            if dummy_pose is not None:
                report['final_ground_truth_distance_m'] = round(sim_distance(report['final_robot_world_pose'], dummy_pose), 3)
        except Exception as exc:
            report['final_world_pose_error'] = str(exc)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('SONUC:', report['termination'], '| gerceklesen adim:', report['actions_executed'], flush=True)
        if 'final_ground_truth_distance_m' in report:
            print('Dummy dunya koordinatina uzaklik:', report['final_ground_truth_distance_m'], 'm | KAMERA TESPITI DEGIL', flush=True)
        print('RAPOR:', report_path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-sim', action='store_true')
    parser.add_argument('--max-actions', type=int, default=80)
    parser.add_argument('--max-seconds', type=int, default=700)
    parser.add_argument('--sensor-timeout', type=float, default=12.0)
    parser.add_argument('--photo-every', type=int, default=5)
    parser.add_argument('--max-consecutive-turns', type=int, default=8)
    parser.add_argument('--max-recovery-scans', type=int, default=3)
    parser.add_argument('--max-radius', type=float, default=14.0)
    parser.add_argument('--proximity-threshold', type=float, default=1.5)
    args = parser.parse_args()
    if not 1 <= args.max_actions <= 120:
        parser.error('max-actions 1..120 olmali')
    if not 20 <= args.max_seconds <= 900:
        parser.error('max-seconds 20..900 olmali')
    if not 3 <= args.sensor_timeout <= 25:
        parser.error('sensor-timeout 3..25 olmali')
    if not 1 <= args.photo_every <= 20:
        parser.error('photo-every 1..20 olmali')
    if not 3 <= args.max_consecutive_turns <= 12:
        parser.error('max-consecutive-turns 3..12 olmali')
    if not 1 <= args.max_recovery_scans <= 5:
        parser.error('max-recovery-scans 1..5 olmali')
    if not 2 <= args.max_radius <= 15:
        parser.error('max-radius 2..15 olmali')
    if not 0.5 <= args.proximity_threshold <= 2:
        parser.error('proximity-threshold 0.5..2 olmali')
    run(args)


if __name__ == '__main__':
    main()
