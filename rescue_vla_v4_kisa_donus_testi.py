import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from rescue_vla_v4_donus_onkontrol import robot_bounds

ROOT = Path.home() / 'rescue_ugv'
OUTPUT = ROOT / 'runs/rescue_vla_v4/turn_experiments'
MARGIN_M = 0.25
TARGET_DEG = 12.0
MAX_DEG = 17.0
SPEED_RAD_S = 0.12
MAX_DURATION_S = 5.0
MAX_DRIFT_M = 0.08


def angular_difference(new, old):
    return math.atan2(math.sin(new - old), math.cos(new - old))


class TestNode(Node):
    def __init__(self):
        super().__init__('rescue_vla_v4_kisa_donus_kontrol')
        self.publisher = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.scan = None
        self.pose = None
        self.scan_at = 0.0
        self.odom_at = 0.0
        self.sent_motion_commands = 0

    def on_scan(self, msg):
        self.scan = msg
        self.scan_at = time.monotonic()

    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (float(p.position.x), float(p.position.y), yaw)
        self.odom_at = time.monotonic()

    def fresh(self):
        now = time.monotonic()
        return self.scan is not None and self.pose is not None and now - self.scan_at < 0.8 and now - self.odom_at < 0.8

    def watchdog_ready(self):
        return (self.count_subscribers('/rescue_ugv/cmd_vel_request') == 1
                and self.count_publishers('/rescue_ugv/cmd_vel_request') == 1
                and self.count_publishers('/model/rescue_ugv/cmd_vel') == 1
                and self.count_subscribers('/model/rescue_ugv/cmd_vel') >= 1)

    def distances(self):
        msg = self.scan
        if msg is None or len(msg.ranges) < 180 or msg.angle_increment <= 0:
            return None
        if not (0.0 < msg.range_min < msg.range_max):
            return None
        groups = {'SOL': [], 'SAG': [], 'ON': []}
        valid = []
        for i, raw in enumerate(msg.ranges):
            distance = float(raw)
            if math.isinf(distance) and distance > 0:
                distance = float(msg.range_max)
            elif not math.isfinite(distance) or not (msg.range_min <= distance <= msg.range_max):
                return None
            valid.append(distance)
            angle = math.degrees(angular_difference(msg.angle_min + i * msg.angle_increment, 0.0))
            if 55 <= angle < 125:
                groups['SOL'].append(distance)
            if -125 <= angle < -55:
                groups['SAG'].append(distance)
            if -18 <= angle < 18:
                groups['ON'].append(distance)
        if not all(groups.values()):
            return None
        return {'min_all': min(valid), 'front': min(groups['ON']), 'left': min(groups['SOL']), 'right': min(groups['SAG'])}

    def command(self, angular=0.0):
        msg = Twist()
        msg.angular.z = float(angular)
        self.publisher.publish(msg)
        if angular != 0.0:
            self.sent_motion_commands += 1

    def stop(self):
        for _ in range(12):
            self.command()
            rclpy.spin_once(self, timeout_sec=0.05)


def wait_ready(node, timeout=12.0):
    end = time.monotonic() + timeout
    while rclpy.ok() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.08)
        if node.fresh():
            return True
    return False


def run_turn(node, direction, required_clearance):
    first_pose = node.pose
    started = time.monotonic()
    sign = 1 if direction == 'SOLA' else -1
    status = 'SURE_DOLDU'
    worst_scan = float('inf')
    last_scan = None
    angle = 0.0
    drift = 0.0
    try:
        while rclpy.ok() and time.monotonic() - started < MAX_DURATION_S:
            rclpy.spin_once(node, timeout_sec=0.05)
            if not node.fresh():
                status = 'SENSOR_ESKIDI'
                break
            if not node.watchdog_ready():
                status = 'WATCHDOG_YOK_VEYA_CAKISAN_YAYINCI'
                break
            last_scan = node.distances()
            if last_scan is None:
                status = 'LIDAR_GECERSIZ'
                break
            worst_scan = min(worst_scan, last_scan['min_all'])
            if worst_scan < required_clearance:
                status = 'BOSLUK_YETERSIZ'
                break
            pose = node.pose
            signed_angle = sign * math.degrees(angular_difference(pose[2], first_pose[2]))
            angle = signed_angle
            drift = math.hypot(pose[0] - first_pose[0], pose[1] - first_pose[1])
            if drift > MAX_DRIFT_M or signed_angle < -3.0 or signed_angle > MAX_DEG:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if signed_angle >= TARGET_DEG:
                status = 'HEDEF_ACIYA_ULASILDI'
                break
            if time.monotonic() - started > 2.5 and signed_angle < 1.0:
                status = 'DONUS_GERCEKLESMEDI'
                break
            node.command(sign * SPEED_RAD_S)
    finally:
        node.stop()
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
    if node.pose is not None:
        angle = sign * math.degrees(angular_difference(node.pose[2], first_pose[2]))
        drift = math.hypot(node.pose[0] - first_pose[0], node.pose[1] - first_pose[1])
    last_scan = node.distances() if node.fresh() else None
    if status == 'HEDEF_ACIYA_ULASILDI' and (not (TARGET_DEG <= angle <= MAX_DEG) or drift > MAX_DRIFT_M or last_scan is None or last_scan['min_all'] < required_clearance):
        status = 'SON_KONTROL_BASARISIZ'
    return {'status': status, 'angle_deg': round(angle, 3), 'drift_m': round(drift, 4),
            'minimum_scan_during_m': None if math.isinf(worst_scan) else round(worst_scan, 4),
            'final_scan': last_scan, 'motion_commands': node.sent_motion_commands}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=['SOLA', 'SAGA'], default='SOLA')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = OUTPUT / stamp
    out.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'rescue_vla_v4_micro_turn_v1', 'direction': args.direction,
              'mode': 'EXECUTE' if args.execute else 'DRY_RUN', 'training_approved': False,
              'turn_safety_verified': False, 'status': 'BASLAMADI'}
    node = None
    ros_started = False
    try:
        radius, offset, _ = robot_bounds()
        required = radius + offset + MARGIN_M
        report['radius_bound_m'] = radius
        report['sensor_offset_m'] = offset
        report['required_min_scan_m'] = required
        rclpy.init()
        ros_started = True
        node = TestNode()
        print('=== V4 KISA DONUS KONTROLU ===', flush=True)
        print('Mod:', report['mode'], '| Yon:', args.direction)
        print('Gerekli min 360 LiDAR:', round(required, 3), 'm')
        if not wait_ready(node):
            report['status'] = 'SENSOR_HAZIR_DEGIL'
            return
        distances = node.distances()
        report['initial_scan'] = distances
        report['initial_odometry'] = node.pose
        watchdog = node.watchdog_ready()
        report['watchdog_ready'] = watchdog
        if distances is None:
            report['status'] = 'LIDAR_GECERSIZ'
            print('LIDAR GECERSIZ, HAREKET YOK')
            return
        print('Ilk LiDAR:', {k: round(v, 3) for k, v in distances.items()})
        print('Watchdog ve tek komut yayinlayici:', 'OK' if watchdog else 'YOK_VEYA_CAKISMA')
        gap = distances['left'] - distances['right'] if args.direction == 'SOLA' else distances['right'] - distances['left']
        if distances['min_all'] < required:
            report['status'] = 'GUVENLI_BOSLUK_YOK'
            return
        if distances['front'] >= 1.8 or gap < 0.8:
            report['status'] = 'YANLIS_SENARYO'
            return
        if not watchdog:
            report['status'] = 'WATCHDOG_HAZIR_DEGIL'
            return
        if not args.execute:
            report['status'] = 'ON_KOSULLAR_UYGUN_HAREKET_YOK'
            print('KURU TEST UYGUN. Robot hareket ettirilmedi.')
            return
        print('GUVENLIK KOSULLARI UYGUN. KISA DONUS BASLIYOR.')
        report['execution'] = run_turn(node, args.direction, required)
        report['status'] = report['execution']['status']
        print('Sonuc:', report['status'])
        print('Gercek donus:', report['execution']['angle_deg'], 'derece')
        print('Yer degistirme:', report['execution']['drift_m'], 'm')
        print('Hareket komutu sayisi:', report['execution']['motion_commands'])
    except KeyboardInterrupt:
        report['status'] = 'KULLANICI_DURDURDU'
        print('Kullanici durdurdu.')
    except Exception as exc:
        report['status'] = 'HATA'
        report['error'] = f'{type(exc).__name__}: {exc}'
        print('HATA:', report['error'])
    finally:
        if node is not None:
            node.stop()
            node.destroy_node()
        if ros_started and rclpy.ok():
            rclpy.shutdown()
        (out / 'rapor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Durum:', report['status'])
        print('Rapor:', out / 'rapor.json')
        print('Egitim onayi: YOK')


if __name__ == '__main__':
    main()
