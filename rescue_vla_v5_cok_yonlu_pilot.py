import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from rescue_vla_ros_entegrasyon_v1 import GuardedRobot, watchdog_check, angular_distance
from rescue_vla_v4_donus_onkontrol import robot_bounds
from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import (
    ReadOnlyV5,
    current_snapshot,
    evaluate_snapshot,
    gazebo_guard,
    micro_forward_sim,
    min_scan_clearance,
    sahne_tutarliligi,
    sim_forward_safety_gate,
    wait_snapshot,
)

ROOT = Path.home() / 'rescue_ugv'
TURN_TARGET_DEG = 10.0
TURN_MAX_DEG = 15.0
TURN_SPEED_RAD_S = 0.10
TURN_MAX_SECONDS = 5.0
TURN_MAX_DRIFT_M = 0.06
TURN_MIN_SIDE_M = 1.60
TURN_MIN_SIDE_ADVANTAGE_M = 0.70


def strict_360_clearance(node):
    scan = node.scan_message
    if scan is None or len(scan.ranges) < 180:
        return None
    if not (0 < scan.range_min < scan.range_max and math.isfinite(scan.range_min) and math.isfinite(scan.range_max)):
        return None
    vals = np.asarray(scan.ranges, dtype=np.float64)
    valid = np.isposinf(vals) | (np.isfinite(vals) & (vals >= scan.range_min) & (vals <= scan.range_max))
    if not bool(np.all(valid)):
        return None
    distances = np.where(np.isposinf(vals[valid]), scan.range_max, vals[valid])
    if not distances.size or not np.isfinite(distances).all():
        return None
    return float(distances.min())


def turn_precheck(snapshot, prediction, node, watchdog_ok):
    reasons = []
    action = prediction['action']
    if action not in ('SOLA', 'SAGA'):
        reasons.append('V5_DONUS_KARARI_YOK')
    if prediction['confidence'] < 0.90 or prediction['intent_explore'] < 0.95:
        reasons.append('MODEL_GUVENI_YETERSIZ')
    if not watchdog_ok:
        reasons.append('WATCHDOG_TEK_YOL_DEGIL')
    if not node.sensor_fresh():
        reasons.append('SENSOR_GUNCEL_DEGIL')
    if snapshot['receive_skew_ms'] > 80:
        reasons.append('SENSOR_ZAMAN_FARKI')
    radius, offset, _ = robot_bounds()
    required = max(1.10, radius + offset + 0.25)
    minimum = strict_360_clearance(node)
    if minimum is None or minimum < required:
        reasons.append('DONUS_DAIRESINDE_BOSLUK_YETERSIZ')
    sectors = snapshot['sectors']
    for key in ('SOL', 'SAG', 'SOL_ON', 'SAG_ON', 'ON'):
        entry = sectors.get(key, {})
        value = entry.get('min_m')
        if value is None or not math.isfinite(float(value)) or entry.get('valid_beams', 0) / max(1, entry.get('total_beams', 0)) < 0.90:
            reasons.append('SEKTOR_GECERSIZ_' + key)
    left = sectors.get('SOL', {}).get('min_m')
    right = sectors.get('SAG', {}).get('min_m')
    if left is not None and right is not None and math.isfinite(float(left)) and math.isfinite(float(right)):
        wanted = float(left) if action == 'SOLA' else float(right)
        opposite = float(right) if action == 'SOLA' else float(left)
        if wanted < TURN_MIN_SIDE_M or wanted - opposite < TURN_MIN_SIDE_ADVANTAGE_M:
            reasons.append('DONUS_YONU_ACIKLIK_KANITI_YETERSIZ')
    else:
        reasons.append('YAN_LIDAR_KARSILASTIRILAMADI')
    return {
        'allowed': not reasons,
        'reasons': reasons,
        'required_min_scan_m': round(required, 4),
        'measured_min_scan_m': None if minimum is None else round(minimum, 4),
        'left_m': left,
        'right_m': right,
        'limit_target_deg': TURN_TARGET_DEG,
        'turn_verified_3d': False,
        'navigation_approved': False,
    }


def issue_angular(node, value):
    cmd = Twist()
    cmd.angular.z = float(value)
    node.publisher.publish(cmd)


def micro_turn_sim(node, action, required):
    initial = dict(node.odom)
    sign = 1.0 if action == 'SOLA' else -1.0
    start = time.monotonic()
    status = 'SURE_DOLDU'
    angle = 0.0
    drift = 0.0
    worst = float('inf')
    commands = 0
    try:
        while rclpy.ok() and time.monotonic() - start < TURN_MAX_SECONDS:
            rclpy.spin_once(node, timeout_sec=0.045)
            if not node.sensor_fresh():
                status = 'SENSOR_ESKIDI'
                break
            if not watchdog_check(node):
                status = 'WATCHDOG_BAGLANTISI_DEGISTI'
                break
            closest = strict_360_clearance(node)
            if closest is None or closest < required:
                status = 'DAIRESEL_BOSLUK_YETERSIZ'
                break
            worst = min(worst, closest)
            odom = node.odom
            angle = sign * math.degrees(angular_distance(odom['yaw_rad'], initial['yaw_rad']))
            drift = math.hypot(odom['x'] - initial['x'], odom['y'] - initial['y'])
            if drift > TURN_MAX_DRIFT_M or angle < -3.0 or angle > TURN_MAX_DEG:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if angle >= TURN_TARGET_DEG:
                status = 'HEDEF_ACIYA_ULASILDI'
                break
            if time.monotonic() - start > 2.7 and angle < 1.0:
                status = 'DONUS_GERCEKLESMEDI'
                break
            issue_angular(node, sign * TURN_SPEED_RAD_S)
            commands += 1
    finally:
        node.emergency_stop()
        end = time.monotonic() + 0.30
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.04)
    if node.odom is not None:
        angle = sign * math.degrees(angular_distance(node.odom['yaw_rad'], initial['yaw_rad']))
        drift = math.hypot(node.odom['x'] - initial['x'], node.odom['y'] - initial['y'])
    if status == 'HEDEF_ACIYA_ULASILDI' and (not TURN_TARGET_DEG <= angle <= TURN_MAX_DEG or drift > TURN_MAX_DRIFT_M):
        status = 'SON_KONTROL_BASARISIZ'
    return {
        'status': status,
        'turn_deg': round(angle, 3),
        'drift_m': round(drift, 4),
        'min_scan_during_m': None if not math.isfinite(worst) else round(worst, 4),
        'commands_sent': commands,
    }


def run(args):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / 'runs' / 'rescue_vla_v5' / 'multiaction_sim' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    report_path = folder / 'rapor.json'
    report = {
        'schema': 'rescue_vla_v5_sim_multiaction_one_step_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': args.mode,
        'task': args.task,
        'experimental_checkpoint': True,
        'navigation_approved': False,
        'victim_detection_connected': False,
        'motion_sent': False,
        'status': 'BASLAMADI',
    }
    ros_on = False
    node = None
    print('=== V5 COK YONLU GAZEBO PILOTU ===', flush=True)
    print('Mod:', args.mode, '| Gorev:', args.task, '| Tek eylem, sinirli Gazebo deneyi', flush=True)
    try:
        gazebo_errors = []
        for attempt in range(3):
            try:
                response = gazebo_guard()
                name_ok = re.search(r'(?m)^\s*-\s*Name:\s*rescue_ugv\s*$', response) is not None
                pose_ok = re.search(r'Pose\s*\[\s*XYZ', response) is not None
                if name_ok and pose_ok:
                    report['gazebo_model'] = response
                    break
                gazebo_errors.append('YANIT_UYUSMADI: ' + response[-250:])
            except Exception as exc:
                gazebo_errors.append(type(exc).__name__ + ': ' + str(exc))
            if attempt < 2:
                time.sleep(0.6)
        else:
            raise RuntimeError('Gazebo robot pozu 3 denemede dogrulanamadi: ' + ' | '.join(gazebo_errors))
        policy = ReadOnlyV5()
        rclpy.init()
        ros_on = True
        node = GuardedRobot(execute=args.mode == 'execute-sim')
        old = wait_snapshot(node, args.timeout)
        original_seen = dict(node.seen_at)
        prediction = policy.predict(old, args.task)
        print('V5 karari:', prediction['action'], '| guven:', round(prediction['confidence'], 5), flush=True)
        if not cv2.imwrite(str(folder / 'kamera.png'), old['frame']):
            raise RuntimeError('Kamera kaydedilemedi')
        latest = wait_snapshot(node, args.timeout, after=original_seen)
        same, comparison = sahne_tutarliligi(old, latest)
        report.update({'prediction': prediction, 'scene_consistent': same, 'scene_metrics': comparison,
                       'odom_before': old['odom'], 'odom_latest': latest['odom']})
        if not same:
            report['status'] = 'SAHNE_DEGISTI_HAREKET_YOK'
            return
        watchdog_ok = watchdog_check(node)
        report['watchdog_single_path'] = watchdog_ok
        graph = {'ready_graph_only': watchdog_ok}
        readonly = evaluate_snapshot(latest, prediction, args.task, graph)
        report['readonly_gate'] = readonly
        if args.task == 'dur' or prediction['action'] == 'DUR':
            report['status'] = 'V5_DUR_HAREKET_YOK'
            return
        if prediction['action'] == 'ILERI':
            front_gate = sim_forward_safety_gate(latest, prediction, readonly, watchdog_ok, node, min_scan_clearance(node))
            report['action_gate'] = front_gate
            report['planned_motion'] = {'action': 'ILERI', 'distance_m': 0.12, 'speed_m_s': 0.06}
        elif prediction['action'] in ('SOLA', 'SAGA'):
            report['action_gate'] = turn_precheck(latest, prediction, node, watchdog_ok)
            report['planned_motion'] = {'action': prediction['action'], 'angle_deg': TURN_TARGET_DEG, 'speed_rad_s': TURN_SPEED_RAD_S}
        else:
            report['status'] = 'BILINMEYEN_EYLEM'
            return
        gate = report['action_gate']
        if args.mode == 'plan':
            report['status'] = 'PLAN_UYGUN_HAREKET_YOK' if (gate.get('allowed', gate.get('motion_allowed', False))) else 'PLAN_ENGELLENDI_HAREKET_YOK'
            print('ONKONTROL:', report['status'], gate, flush=True)
            return
        if not gate.get('allowed', gate.get('motion_allowed', False)):
            report['status'] = 'HAREKET_ONAYLANMADI'
            print('HAREKET YOK:', gate.get('reasons'), flush=True)
            return
        after_gate = dict(node.seen_at)
        final = wait_snapshot(node, min(args.timeout, 5.0), after=after_gate)
        final_same, final_metrics = sahne_tutarliligi(old, final)
        report['last_scene_consistent'] = final_same
        report['last_scene_metrics'] = final_metrics
        if not final_same:
            report['status'] = 'SON_SENSORDE_SAHNE_DEGISTI'
            return
        watchdog_now = watchdog_check(node)
        ro_final = evaluate_snapshot(final, prediction, args.task, {'ready_graph_only': watchdog_now})
        if prediction['action'] == 'ILERI':
            latest_gate = sim_forward_safety_gate(final, prediction, ro_final, watchdog_now, node, min_scan_clearance(node))
        else:
            latest_gate = turn_precheck(final, prediction, node, watchdog_now)
        report['last_gate'] = latest_gate
        if not latest_gate.get('allowed', latest_gate.get('motion_allowed', False)):
            report['status'] = 'SON_GUVENLIK_KONTROLU_RED'
            return
        report['motion_sent'] = True
        if prediction['action'] == 'ILERI':
            motion = micro_forward_sim(node, target=0.12)
            success = motion['status'] == 'HEDEF_MESAFE' and 0.09 <= motion['progress_m'] <= 0.16
        else:
            motion = micro_turn_sim(node, prediction['action'], latest_gate['required_min_scan_m'])
            success = motion['status'] == 'HEDEF_ACIYA_ULASILDI'
        report['motion'] = motion
        report['status'] = 'TEK_EYLEM_TAMAMLANDI' if success else 'HAREKET_DURDURULDU'
        print('HAREKET:', motion, flush=True)
    except KeyboardInterrupt:
        report['status'] = 'KULLANICI_DURDURDU'
    except Exception as exc:
        report['status'] = 'GUVENLI_DUR_HATA'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        print('HATA:', report['error'], flush=True)
    finally:
        if node is not None:
            try:
                node.emergency_stop()
            finally:
                node.destroy_node()
        if ros_on and rclpy.ok():
            rclpy.shutdown()
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('SONUC:', report['status'], flush=True)
        print('RAPOR:', report_path, flush=True)
        print('KAZAZEDE ALGISI YOK | OTONOM NAVIGASYON ONAYSIZ', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('plan', 'execute-sim'), default='plan')
    parser.add_argument('--task', choices=('kesif', 'dur'), default='kesif')
    parser.add_argument('--timeout', type=float, default=12.0)
    args = parser.parse_args()
    if not 0 < args.timeout <= 30:
        parser.error('timeout 0..30 araliginda olmali')
    run(args)


if __name__ == '__main__':
    main()
