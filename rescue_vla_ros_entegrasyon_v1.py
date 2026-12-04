import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from rescue_vla_canli_karar_v1 import BASE, CHECKPOINT, DEFAULT_INSTRUCTION, Observation, infer, load_model

START_CLEARANCE = 1.80
STOP_CLEARANCE = 1.40
MAX_DISTANCE = 0.20
SPEED = 0.08
MAX_MOTION_SECONDS = 8.0


class GuardedRobot(Observation):
    def __init__(self, execute):
        super().__init__()
        self.scan_message = None
        self.publisher = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10) if execute else None

    def on_scan(self, msg):
        super().on_scan(msg)
        self.scan_message = msg

    def front_clearance(self):
        msg = self.scan_message
        if msg is None or not msg.ranges or not math.isfinite(msg.angle_increment) or msg.angle_increment == 0:
            return None
        data = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(data.size) * msg.angle_increment
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        chosen = data[np.abs(angles) <= math.radians(25)]
        if chosen.size < 10:
            return None
        valid = np.isposinf(chosen) | (np.isfinite(chosen) & (chosen >= msg.range_min) & (chosen <= msg.range_max))
        if int(np.count_nonzero(valid)) < max(10, int(math.ceil(chosen.size * 0.8))):
            return None
        values = np.where(np.isposinf(chosen[valid]), msg.range_max, chosen[valid])
        return float(np.min(values)) if values.size else None

    def sensor_fresh(self):
        now = time.monotonic()
        return (
            self.ready()
            and now - self.seen_at['scan'] < 0.8
            and now - self.seen_at['odom'] < 0.8
        )

    def command(self, speed):
        if self.publisher is None:
            return
        message = Twist()
        message.linear.x = float(speed)
        self.publisher.publish(message)

    def emergency_stop(self):
        if self.publisher is None:
            return
        for _ in range(12):
            self.command(0.0)
            rclpy.spin_once(self, timeout_sec=0.06)


def wait_fresh(node, timeout, after=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.10)
        if not node.sensor_fresh():
            continue
        if after is not None and any(node.seen_at[name] <= after for name in ('scan', 'odom', 'camera')):
            continue
        return True
    return False


def action_gate(prediction, front, fresh, watchdog_ready):
    if not fresh:
        return False, 'SENSOR_ESKI_VEYA_EKSIK'
    if front is None or not math.isfinite(front) or front < 0:
        return False, 'LIDAR_ON_GECERSIZ'
    if prediction['selected_action'] == 'DUR' or prediction['raw_action'] == 'DUR' or prediction['stop_probability'] >= prediction['stop_threshold']:
        return False, 'MODEL_DUR'
    if prediction['selected_action'] != 'ILERI' or prediction['raw_action'] != 'ILERI':
        return False, 'DONUS_KONTROLCUSU_HENUZ_YOK'
    if prediction['action_probabilities']['ILERI'] < 0.70:
        return False, 'DUSUK_EYLEM_SKORU'
    if front < START_CLEARANCE:
        return False, 'ON_MESAFE_YETERSIZ'
    if not watchdog_ready:
        return False, 'WATCHDOG_BAGLANTISI_YOK'
    return True, 'KISA_ILERI_ICIN_ADAY'


def watchdog_check(node):
    if node.count_subscribers('/rescue_ugv/cmd_vel_request') < 1:
        return False
    if node.count_publishers('/model/rescue_ugv/cmd_vel') != 1:
        return False
    if node.count_subscribers('/model/rescue_ugv/cmd_vel') < 1:
        return False
    if node.publisher is not None and node.count_publishers('/rescue_ugv/cmd_vel_request') != 1:
        return False
    return True


def angular_distance(a, b):
    return math.atan2(math.sin(a-b), math.cos(a-b))


def micro_step(node):
    initial = dict(node.odom)
    started = time.monotonic()
    progress = 0.0
    reason = 'ZAMAN_ASIMI'
    last_front = node.front_clearance()
    try:
        while rclpy.ok() and time.monotonic() - started < MAX_MOTION_SECONDS:
            rclpy.spin_once(node, timeout_sec=0.06)
            if not node.sensor_fresh():
                reason = 'SENSOR_ESKIDI'
                break
            if not watchdog_check(node):
                reason = 'WATCHDOG_KESILDI_VEYA_CAKISAN_KOMUT'
                break
            front = node.front_clearance()
            last_front = front
            if front is None or front < STOP_CLEARANCE:
                reason = 'ENGEL_DURUSU'
                break
            pose = node.odom
            dx = pose['x'] - initial['x']
            dy = pose['y'] - initial['y']
            progress = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
            drift = abs(math.degrees(angular_distance(pose['yaw_rad'], initial['yaw_rad'])))
            if progress >= MAX_DISTANCE:
                reason = 'MESAFE_TAMAMLANDI'
                break
            if progress < -0.05 or drift > 10:
                reason = 'BEKLENMEYEN_HAREKET'
                break
            if time.monotonic() - started >= 4.0 and progress < 0.025:
                reason = 'ILERLEME_YOK'
                break
            node.command(SPEED)
    finally:
        node.emergency_stop()
        end = time.monotonic() + 0.6
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.06)
        if node.odom is not None:
            dx = node.odom['x'] - initial['x']
            dy = node.odom['y'] - initial['y']
            progress = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
    return {'motion_status': reason, 'forward_progress_m': round(progress, 3), 'initial_pose': initial, 'final_pose': dict(node.odom) if node.odom else None, 'front_lidar_end_m': last_front}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()

    result_dir = BASE / 'runs/rescue_vla_v3' / ('ros_entegrasyon_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    result_dir.mkdir(parents=True, exist_ok=False)
    report_path = result_dir / 'rapor.json'
    report = {'mode': 'EXECUTE' if args.execute else 'DRY_RUN', 'instruction': args.instruction, 'model_checkpoint': str(CHECKPOINT), 'motion_command_published': False}
    print('=== RESCUE-VLA ROS 2 ENTEGRASYON V1 ===', flush=True)
    print('Mod:', 'KONTROLLU_HAREKET' if args.execute else 'SADECE_KARAR_TESTI', flush=True)
    print('Hareket ust siniri: 0.20 m, hiz: 0.08 m/s', flush=True)

    node = None
    started_ros = False
    try:
        model, checkpoint = load_model()
        rclpy.init()
        started_ros = True
        node = GuardedRobot(args.execute)
        if not wait_fresh(node, args.timeout):
            raise RuntimeError('Kamera, LiDAR veya odometri guncel degil')
        frame = node.camera.copy()
        inference_front = node.front
        inference_pose = dict(node.odom)
        prediction = infer(model, checkpoint, frame, inference_front, args.instruction)
        if not cv2.imwrite(str(result_dir / 'kamera.png'), frame):
            raise RuntimeError('Kamera goruntusu yazilamadi')
        report['checkpoint_sha256'] = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
        report['vla_result'] = prediction
        report['inference_front_m'] = inference_front
        report['inference_pose'] = inference_pose
        refreshed_after = time.monotonic()
        refreshed = wait_fresh(node, min(5.0, args.timeout), after=refreshed_after)
        front = node.front_clearance() if refreshed else None
        watchdog_ok = watchdog_check(node) if args.execute else False
        ready, reason = action_gate(prediction, front, refreshed, watchdog_ok if args.execute else True)
        report['safety'] = {'allowed': ready, 'reason': reason, 'front_clearance_m': front, 'watchdog_verified': watchdog_ok if args.execute else 'NOT_CHECKED_DRY_RUN', 'start_clearance_m': START_CLEARANCE, 'stop_clearance_m': STOP_CLEARANCE}
        print('VLA:', prediction['selected_action'], '| Ham:', prediction['raw_action'], '| ILERI skoru:', prediction['action_probabilities']['ILERI'], '| Stop:', prediction['stop_probability'])
        print('LiDAR on:', f'{front:.2f} m' if front is not None else 'YOK')
        print('Emniyet:', 'ADAY_UYGUN' if ready else 'DUR', '| Neden:', reason)
        if args.execute and ready:
            print('Watchdog uzerinden tek kisa ileri hareket basliyor')
            report['motion_command_published'] = True
            report['execution'] = micro_step(node)
            print('Hareket sonucu:', report['execution']['motion_status'])
            print('Ilerleme:', report['execution']['forward_progress_m'], 'm')
        elif args.execute:
            node.emergency_stop()
            report['execution'] = {'motion_status': 'GUVENLIK_NEDENIYLE_DURDU'}
            print('Hareket engellendi. Robot durduruldu.')
        else:
            report['execution'] = {'motion_status': 'KURU_TEST_HAREKET_YOK'}
            print('Kuru test: hareket komutu gonderilmedi.')
    except KeyboardInterrupt:
        report['error'] = 'KULLANICI_DURDURDU'
        print('Kullanici durdurdu')
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print('HATA:', report['error'])
    finally:
        if node is not None:
            if args.execute:
                node.emergency_stop()
            node.destroy_node()
        if started_ros and rclpy.ok():
            rclpy.shutdown()
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('RAPOR:', report_path)
        print('KAMERA:', result_dir / 'kamera.png' if (result_dir / 'kamera.png').exists() else 'YOK')


if __name__ == '__main__':
    main()
