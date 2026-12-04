#!/usr/bin/env python3
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

ROOT = Path(__file__).resolve().parents[1]


def stamp_seconds(msg):
    return msg.sec + msg.nanosec / 1e9


def iso_now():
    return datetime.now(timezone.utc).isoformat()


def terminate_group(process, label):
    if process is None or process.poll() is not None:
        return
    for sig, grace in ((signal.SIGINT, 4), (signal.SIGTERM, 3), (signal.SIGKILL, 1)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=grace)
            break
        except subprocess.TimeoutExpired:
            pass
    print(f'SUREC_KAPATILDI {label}: {process.poll()}', flush=True)


class Supervisor(Node):
    def __init__(self, args):
        super().__init__('rescue_final_supervisor')
        self.args = args
        self.last_received = {}
        self.timestamps = {}
        self.odom = None
        self.odom_total_m = 0.0
        self.odom_jumps = 0
        self.previous_xy = None
        self.stop_started = None
        self.stopped_since = None
        self.stop_verified = False
        self.detected = None
        self.detection_messages = 0
        self.stale_detections = 0
        self.cancel_futures = {}
        self.cancel_responses = {}
        self.statuses = {}
        self.errors = []
        self.mission_started = False
        self.failure_sensor_health = {}
        self.sub_detect = self.create_subscription(String, '/rescue_ugv/victim_detection', self.on_detection, 10)
        self.sub_odom = self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.sub_scan = self.create_subscription(LaserScan, '/rescue_ugv/scan', lambda msg: self.record('scan', msg.header.stamp), qos_profile_sensor_data)
        self.sub_clock = self.create_subscription(Clock, '/clock', lambda msg: self.record('clock', msg.clock), qos_profile_sensor_data)
        self.sub_status = self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status', self.on_status, 10)
        self.cancel_clients = {
            name: self.create_client(CancelGoal, f'/{name}/_action/cancel_goal')
            for name in ('navigate_to_pose', 'navigate_through_poses', 'follow_waypoints', 'spin', 'backup')
        }

    def record(self, name, stamp):
        now = time.monotonic()
        val = stamp_seconds(stamp)
        previous = self.timestamps.get(name)
        if previous is not None and val + 0.3 < previous:
            self.errors.append(f'{name}_TIME_BACKWARD:{round(previous - val, 2)}')
        self.last_received[name] = now
        self.timestamps[name] = val

    def on_odom(self, msg):
        self.record('odom', msg.header.stamp)
        pose = msg.pose.pose.position
        xy = (pose.x, pose.y)
        if self.previous_xy is not None:
            dist = math.dist(xy, self.previous_xy)
            if dist > 0.5:
                self.odom_jumps += 1
                self.errors.append(f'ODOM_POSITION_JUMP:{round(dist, 3)}')
            else:
                self.odom_total_m += dist
        self.previous_xy = xy
        v = msg.twist.twist
        self.odom = {
            'x': round(pose.x, 4),
            'y': round(pose.y, 4),
            'linear_x': round(v.linear.x, 4),
            'angular_z': round(v.angular.z, 4),
            'stamp': round(stamp_seconds(msg.header.stamp), 4),
        }
        if self.stop_started is not None:
            moving = abs(v.linear.x) > 0.03 or abs(v.angular.z) > 0.05
            if moving:
                self.stopped_since = None
            elif self.stopped_since is None:
                self.stopped_since = time.monotonic()

    def on_detection(self, msg):
        self.detection_messages += 1
        self.last_received['detector'] = time.monotonic()
        try:
            payload = json.loads(msg.data)
            if not isinstance(payload, dict):
                return
            if payload.get('detected') is not True:
                return
            if int(payload.get('consecutive_frames', 0)) < 3:
                return
            conf = float(payload.get('confidence', 0.0))
            bbox = payload.get('bbox')
            if not (self.args.conf_min <= conf <= 1.0):
                return
            if not isinstance(bbox, list) or len(bbox) != 4:
                return
            if not all(math.isfinite(float(x)) for x in bbox):
                return
            if not (float(bbox[2]) > float(bbox[0]) and float(bbox[3]) > float(bbox[1])):
                return
            try:
                when = datetime.fromisoformat(payload['timestamp'].replace('Z', '+00:00'))
                age = abs((datetime.now(timezone.utc) - when.astimezone(timezone.utc)).total_seconds())
                if age > 5:
                    self.stale_detections += 1
                    return
            except (KeyError, TypeError, ValueError):
                return
            if self.detected is None:
                self.detected = payload
                print('KAZAZEDE_ADAYI: detected=true | confidence=', conf, '| bbox=', bbox, flush=True)
                print('KONUM: uncertain_2d_only | DOGRULAMA: 3+ kare | NAV2_IPTAL_EDILECEK', flush=True)
        except (ValueError, TypeError, OverflowError):
            return

    def on_status(self, msg):
        for item in msg.status_list:
            uid = bytes(item.goal_info.goal_id.uuid).hex()
            self.statuses[uid] = int(item.status)

    def ready(self, require_detection=True, age=5.0):
        now = time.monotonic()
        required = ['clock', 'scan', 'odom'] + (['detector'] if require_detection else [])
        return all(now - self.last_received.get(name, -1e9) <= age for name in required)

    def sensor_health(self):
        now = time.monotonic()
        return {
            name: round(now - self.last_received[name], 3)
            if name in self.last_received else None
            for name in ('clock', 'scan', 'odom', 'detector')
        }

    def request_cancel(self):
        for name, client in self.cancel_clients.items():
            if not client.service_is_ready():
                self.cancel_responses[name] = {'service': 'unavailable'}
                continue
            request = CancelGoal.Request()
            try:
                self.cancel_futures[name] = client.call_async(request)
                print('NAV2_IPTAL_ISTEGI:', name, flush=True)
            except Exception as exc:
                self.cancel_responses[name] = {'error': str(exc)}

    def finish_cancel(self, seconds=4.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(f.done() for f in self.cancel_futures.values()):
                break
        for name, future in self.cancel_futures.items():
            if not future.done():
                self.cancel_responses[name] = {'error': 'timeout'}
                continue
            try:
                response = future.result()
                self.cancel_responses[name] = {
                    'return_code': response.return_code,
                    'goals_canceling': len(response.goals_canceling),
                }
            except Exception as exc:
                self.cancel_responses[name] = {'error': str(exc)}
        print('NAV2_IPTAL_YANITLARI:', json.dumps(self.cancel_responses, ensure_ascii=False), flush=True)

    def verify_stop(self, seconds=10):
        self.stop_started = time.monotonic()
        self.stopped_since = None
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.stopped_since is not None
                    and time.monotonic() - self.stopped_since >= 1.5
                    and time.monotonic() - self.last_received.get('odom', -1e9) < 1.0):
                self.stop_verified = True
                break
        print('GERCEK_DURUS_ODOMETRI:', 'DOGRULANDI' if self.stop_verified else 'DOGRULANAMADI', flush=True)
        print('SON_ODOMETRI:', self.odom, flush=True)


def safety_check(node, timeout=12):
    script = ROOT / 'rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py'
    if not script.exists():
        return False, 'Watchdog kontrol betigi bulunamadi'
    process = None
    try:
        process = subprocess.Popen(
            [sys.executable, str(script), '--mode', 'check'],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + timeout
        while process.poll() is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            return False, 'GUVENLIK_KONTROLU_ZAMAN_ASIMI'
        output, _ = process.communicate(timeout=1.0)
        output = output.strip()
        return process.returncode == 0 and 'Sonuc: BAGLANTI_UYGUN' in output, output
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


def wait_until(node, predicate, timeout, label):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if predicate():
            print('HAZIR:', label, flush=True)
            return True
    print('HAZIR_DEGIL:', label, flush=True)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-goals', type=int, default=36)
    parser.add_argument('--max-minutes', type=float, default=20)
    parser.add_argument('--conf-min', type=float, default=0.20)
    parser.add_argument('--startup-timeout', type=float, default=90)
    args = parser.parse_args()
    if not 1 <= args.max_goals <= 60 or not 1 <= args.max_minutes <= 60 or not 0 < args.conf_min <= 1:
        parser.error('Parametreler gecersiz')
    run_dir = ROOT / 'runs/rescue_vla_nav2/final_integration' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir.mkdir(parents=True, exist_ok=True)
    detector = None
    mission = None
    result = 'NOT_STARTED'
    reason = ''
    rclpy.init()
    node = Supervisor(args)
    report = {}
    interrupted = False
    try:
        print('=== RESCUE FINAL | ARZU YOLO + VLA NAV2 + WATCHDOG ===', flush=True)
        print('LOG:', run_dir, flush=True)
        for i in range(4):
            ok, output = safety_check(node)
            if ok and wait_until(node, lambda: node.ready(False), 6, 'clock lidar odom'):
                print('ILK_GUVENLIK_KONTROLU: BAGLANTI_UYGUN', flush=True)
                break
            print(f'GUVENLIK_KONTROLU_DENEME_{i+1}:', output[-350:], flush=True)
            time.sleep(2)
        else:
            result, reason = 'STARTUP_BLOCKED', 'Watchdog veya sensor baglantisi hazir degil'
            return 2
        detector_script = ROOT / 'rescue_final_integration/victim_detector_live.py'
        detector_env = dict(os.environ)
        detector_env['OMP_NUM_THREADS'] = '2'
        detector_env['OPENBLAS_NUM_THREADS'] = '2'
        detector_env['MKL_NUM_THREADS'] = '2'
        detector = subprocess.Popen([sys.executable, '-u', str(detector_script), '--conf', str(args.conf_min)], cwd=ROOT, env=detector_env, start_new_session=True)
        print('ARZU_YOLO_PID:', detector.pid, flush=True)
        if not wait_until(node, lambda: node.ready(True) or detector.poll() is not None or node.detected is not None, args.startup_timeout, 'YOLO topic ve sensorler'):
            result, reason = 'STARTUP_BLOCKED', 'YOLO algilayicisi veri yayimlamiyor'
            return 2
        if detector.poll() is not None:
            result, reason = 'STARTUP_BLOCKED', f'YOLO sureci kapandi: {detector.returncode}'
            return 2
        if node.detected is not None:
            result, reason = 'DETECTED_BEFORE_MOTION', 'Robot harekete baslamadan insan adayi goruldu'
            print('HAREKET_BASLAMADI: Kazazede adayi kamera goruntusunde', flush=True)
            node.verify_stop(4)
            return 0
        for i in range(4):
            ok, output = safety_check(node)
            if ok and node.ready(True):
                print('SON_GUVENLIK_KONTROLU: BAGLANTI_UYGUN', flush=True)
                break
            print(f'GUVENLIK_YENIDEN_DENEME_{i+1}:', output[-350:], flush=True)
            wait_until(node, lambda: node.ready(True), 4, 'DDS sensor ve YOLO akisi')
        else:
            result, reason = 'STARTUP_BLOCKED', 'Kesif oncesi guvenlik denetimi gecemedi'
            return 2
        if node.detected is not None:
            result, reason = 'DETECTED_BEFORE_MOTION', 'Guvenlik kontrolu sirasinda insan adayi goruldu'
            node.verify_stop(4)
            return 0
        stable_since = None
        deadline = time.monotonic() + 30.0
        baseline = dict(node.last_received)
        stable_ok = False

        print('KARARLI_SENSOR_AKISI_BEKLENIYOR', flush=True)

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

            if node.errors or detector.poll() is not None:
                break

            if node.detected is not None:
                result = 'DETECTED_BEFORE_MOTION'
                reason = 'Kararli sensor kontrolunde insan adayi goruldu'
                node.verify_stop(4)
                return 0 if node.stop_verified else 3

            updated = all(
                node.last_received.get(name, -1e9)
                > baseline.get(name, -1e9)
                for name in ('clock', 'scan', 'odom', 'detector')
            )

            if node.ready(True) and updated:
                if stable_since is None:
                    stable_since = time.monotonic()

                if time.monotonic() - stable_since >= 3.0:
                    stable_ok = True
                    break
            else:
                stable_since = None

        if not stable_ok:
            node.failure_sensor_health = node.sensor_health()
            result = 'STARTUP_BLOCKED'
            reason = 'Sensor akisi kararli degil'
            print('SENSOR_DURUMU:', node.failure_sensor_health, flush=True)
            return 2

        print('KARARLI_SENSOR_AKISI: PASS', flush=True)
        print('SENSOR_DURUMLARI:', node.sensor_health(), flush=True)

        mission_cmd = [
            'bash', str(ROOT / 'rescue_final_integration/kesif_guvenli_baslat.sh'),
            '--max-goals', str(args.max_goals),
            '--max-minutes', str(args.max_minutes),
        ]
        mission = subprocess.Popen(mission_cmd, cwd=ROOT, start_new_session=True)
        node.mission_started = True
        print('KESIF_PID:', mission.pid, '| HEDEF_LIMITI:', args.max_goals, '| SURE_DK:', args.max_minutes, flush=True)
        end = time.monotonic() + args.max_minutes * 60 + 90
        retries = 0
        mission_started_at = time.monotonic()
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.detected is not None:
                result, reason = 'VICTIM_CANDIDATE_STOP', 'Arzu algilayicisindan dogrulanmis tespit bildirimi'
                print('INSAN_ADAYI_BULUNDU: Nav2 hedefi iptal ediliyor', flush=True)
                break
            if node.errors:
                result, reason = 'SAFETY_STOP', 'Zaman veya konum sicramasi: ' + node.errors[0]
                break
            if not node.ready(True, age=6.0):
                node.failure_sensor_health = node.sensor_health()

                failed = [
                    name for name, age in node.failure_sensor_health.items()
                    if age is None or age > 6.0
                ]

                print('SENSOR_ZAMAN_ASIMI:', failed, flush=True)
                print('SENSOR_YASLARI:', node.failure_sensor_health, flush=True)

                result = 'SAFETY_STOP'
                reason = 'Sensor zaman asimi: ' + ', '.join(failed)
                break
            if detector.poll() is not None:
                result, reason = 'SAFETY_STOP', 'YOLO detector sureci kapandi'
                break
            if mission.poll() is not None:
                if (mission.returncode == 2 and retries < 2
                        and time.monotonic() - mission_started_at < 20
                        and node.odom_total_m < 0.10 and node.detected is None):
                    retries += 1
                    print('KESIF_ON_KONTROL_TEKRARI:', retries, flush=True)
                    time.sleep(2)
                    ok, output = safety_check(node)
                    wait_until(node, lambda: node.ready(True), 5, 'Tekrar deneme sensor ve YOLO')
                    if ok and node.ready(True) and not node.errors and node.detected is None:
                        mission = subprocess.Popen(mission_cmd, cwd=ROOT, start_new_session=True)
                        mission_started_at = time.monotonic()
                        print('KESIF_YENIDEN_BASLATILDI_PID:', mission.pid, flush=True)
                        continue
                    result, reason = 'STARTUP_BLOCKED', 'Kesif tekrar guvenlik kontrolu gecemedi: ' + output[-250:]
                    break
                result = 'MISSION_FINISHED' if mission.returncode == 0 else 'MISSION_FAILED'
                reason = f'Kesif sureci kodu: {mission.returncode}'
                break
        else:
            result, reason = 'TIME_LIMIT_STOP', 'Entegrasyon sure limiti doldu'
        if mission is not None and result in ('VICTIM_CANDIDATE_STOP', 'SAFETY_STOP', 'TIME_LIMIT_STOP', 'MISSION_FAILED'):
            node.request_cancel()
        if mission is not None and mission.poll() is None:
            terminate_group(mission, 'KESIF')
        if node.cancel_futures:
            node.finish_cancel()
        if result in ('VICTIM_CANDIDATE_STOP', 'SAFETY_STOP', 'TIME_LIMIT_STOP', 'MISSION_FINISHED', 'MISSION_FAILED'):
            node.verify_stop(10)
        print('FINAL_SONUC:', result, '|', reason, flush=True)
        return 0 if result in ('VICTIM_CANDIDATE_STOP', 'DETECTED_BEFORE_MOTION') and node.stop_verified else 3
    except KeyboardInterrupt:
        interrupted = True
        result, reason = 'OPERATOR_STOP', 'Kullanici Ctrl+C'
        print('OPERATOR_STOP: Nav2 iptal ve guvenli durdurma', flush=True)
        if mission is not None:
            node.request_cancel()
            if mission.poll() is None:
                terminate_group(mission, 'KESIF')
            node.finish_cancel()
        node.verify_stop(10)
        return 130
    finally:
        if mission is not None:
            node.request_cancel()
            if mission.poll() is None:
                terminate_group(mission, 'KESIF')
            node.finish_cancel()
            if not node.stop_verified:
                node.verify_stop(6)
        terminate_group(detector, 'ARZU_YOLO')
        report = {
            'schema': 'rescue_final_arzu_nav2_v1',
            'created_utc': iso_now(),
            'result': result,
            'reason': reason,
            'mission_started': node.mission_started,
            'mission_exit_code': mission.poll() if mission else None,
            'detector_exit_code': detector.poll() if detector else None,
            'victim_candidate': node.detected,
            'victim_detector': f'ARZU_YOLO11N_PERSON_3_FRAMES_CONF_{args.conf_min:.2f}',
            'world_location_verified': False,
            'victim_candidate_found': node.detected is not None,
            'nav2_cancel_confirmed': any(isinstance(v, dict) and v.get('return_code') == 0 and v.get('goals_canceling', 0) > 0 for v in node.cancel_responses.values()) or 5 in node.statuses.values(),
            'mission_active_and_covered_ground_m': round(node.odom_total_m, 3),
            'cancel_responses': node.cancel_responses,
            'nav2_status_snapshot': node.statuses,
            'odom_final': node.odom,
            'odom_distance_approx_m': round(node.odom_total_m, 3),
            'odom_large_jumps': node.odom_jumps,
            'odometry_stopped_verified': node.stop_verified,
            'last_timestamps': node.timestamps,
            'failure_sensor_health': node.failure_sensor_health,
            'detection_messages': node.detection_messages,
            'stale_detection_messages': node.stale_detections,
            'errors': node.errors[-20:],
            'operator_interrupted': interrupted,
        }
        (run_dir / 'final_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('FINAL_RAPOR:', run_dir / 'final_report.json', flush=True)
        print('KAZAZEDE_ADAYI:', bool(node.detected), '| KAT_EDILEN_YOL_M:', round(node.odom_total_m, 3), '| DURUS_DOGRULANDI:', node.stop_verified, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
