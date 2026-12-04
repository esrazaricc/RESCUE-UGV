import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from ultralytics import YOLO

MAX_STEPS = 20
STEP_METERS = 0.38
LINEAR_SPEED = 0.10
ANGULAR_SPEED = 0.22
STOP_DISTANCE = 1.50
START_CLEARANCE = 1.85
MAX_MISSION_SECONDS = 720
PANORAMA_EVERY = 4
MAX_LOCAL_RADIUS = 12.0


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Explorer(Node):
    def __init__(self):
        super().__init__('rescue_otonom_kesif_v3')
        self.cmd = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Image, '/rescue_ugv/camera', self.on_image, qos_profile_sensor_data)
        self.scan = None
        self.pose = None
        self.image = None
        self.timestamps = {'scan': 0.0, 'odom': 0.0, 'image': 0.0}

    def on_scan(self, msg):
        self.scan = msg
        self.timestamps['scan'] = time.monotonic()

    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.position.x, p.position.y, yaw)
        self.timestamps['odom'] = time.monotonic()

    def on_image(self, msg):
        formats = {
            'rgb8': (3, cv2.COLOR_RGB2BGR),
            'bgr8': (3, None),
            'rgba8': (4, cv2.COLOR_RGBA2BGR),
            'bgra8': (4, cv2.COLOR_BGRA2BGR)
        }
        encoding = msg.encoding.lower()
        if encoding not in formats:
            return
        channels, conversion = formats[encoding]
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.step < msg.width * channels or raw.size < msg.step * msg.height:
            return
        frame = raw[:msg.step * msg.height].reshape(msg.height, msg.step)[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        self.image = cv2.cvtColor(frame, conversion) if conversion is not None else frame.copy()
        self.timestamps['image'] = time.monotonic()

    def ready(self):
        now = time.monotonic()
        return self.scan is not None and self.pose is not None and self.image is not None and all(now - stamp < 1.5 for stamp in self.timestamps.values())

    def wait_ready(self, timeout=8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.10)
            if self.ready():
                return True
        return False

    def sensor_report(self):
        now = time.monotonic()
        things = {'scan': self.scan, 'odom': self.pose, 'image': self.image}
        return ', '.join(f'{k}={"YOK" if things[k] is None else f"{now - self.timestamps[k]:.2f}s"}' for k in ('scan', 'odom', 'image'))

    def measure(self, degrees, half_width=18):
        if self.scan is None or not self.scan.ranges or self.scan.angle_increment == 0:
            return None
        msg = self.scan
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        diffs = (angles - math.radians(degrees) + math.pi) % (2 * math.pi) - math.pi
        selected = ranges[np.abs(diffs) <= math.radians(half_width)]
        if len(selected) < 8:
            return None
        valid = np.isposinf(selected) | (np.isfinite(selected) & (selected >= msg.range_min) & (selected <= msg.range_max))
        if np.count_nonzero(valid) < int(0.8 * len(selected)):
            return None
        clean = np.where(np.isposinf(selected[valid]), msg.range_max, selected[valid])
        return float(np.min(clean))

    def around_minimum(self):
        if self.scan is None:
            return None
        msg = self.scan
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        if not ranges.size:
            return None
        valid = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max))
        if np.count_nonzero(valid) < 0.8 * ranges.size:
            return None
        return float(np.min(np.where(np.isposinf(ranges[valid]), msg.range_max, ranges[valid])))

    def publish(self, linear=0.0, angular=0.0):
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)
        self.cmd.publish(msg)

    def stop(self):
        for _ in range(8):
            self.publish()
            rclpy.spin_once(self, timeout_sec=0.05)

    def spin_for(self, duration):
        end = time.monotonic() + duration
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.06)

    def turn(self, degrees):
        if not self.wait_ready():
            print('Donus sensorleri: ' + self.sensor_report(), flush=True)
            return 'SENSOR_EKSIK'
        if abs(degrees) < 3.0:
            return 'OK'
        begin = self.pose[2]
        target = wrap(begin + math.radians(degrees))
        start = time.monotonic()
        limit = max(8.0, abs(degrees) / 8.0 + 6.0)
        try:
            while time.monotonic() - start < limit:
                rclpy.spin_once(self, timeout_sec=0.06)
                if not self.ready():
                    return 'SENSOR_KESILDI'
                minimum = self.around_minimum()
                if minimum is None or minimum < 0.85:
                    return 'DONUS_GUVENLI_DEGIL'
                error = wrap(target - self.pose[2])
                if abs(error) < math.radians(3):
                    return 'OK'
                if time.monotonic() - start > 5.0 and abs(wrap(self.pose[2] - begin)) < math.radians(4):
                    return 'DONUS_YOK'
                speed = min(ANGULAR_SPEED, max(0.10, abs(error) * 0.65))
                self.publish(angular=math.copysign(speed, error))
            return 'DONUS_ZAMAN_ASIMI'
        finally:
            self.stop()
            self.spin_for(0.20)

    def move(self):
        if not self.wait_ready():
            print('Ilerleme sensorleri: ' + self.sensor_report(), flush=True)
            return 'SENSOR_EKSIK', 0.0
        front = self.measure(0, 25)
        if front is None or front < START_CLEARANCE:
            return 'ON_KAPALI', 0.0
        start_pose = self.pose
        start = time.monotonic()
        distance = 0.0
        try:
            while time.monotonic() - start < 11.0:
                rclpy.spin_once(self, timeout_sec=0.06)
                if not self.ready():
                    return 'SENSOR_KESILDI', distance
                front = self.measure(0, 25)
                if front is None:
                    return 'LIDAR_GECERSIZ', distance
                if front < STOP_DISTANCE:
                    return 'ENGEL_DURUSU', distance
                x, y, yaw = self.pose
                dx = x - start_pose[0]
                dy = y - start_pose[1]
                distance = dx * math.cos(start_pose[2]) + dy * math.sin(start_pose[2])
                if distance >= STEP_METERS:
                    return 'OK', distance
                if abs(wrap(yaw - start_pose[2])) > math.radians(10) or distance < -0.08:
                    return 'BEKLENMEYEN_HAREKET', distance
                if time.monotonic() - start > 5.0 and distance < 0.05:
                    return 'ILERLEME_YOK', distance
                if math.hypot(x, y) > MAX_LOCAL_RADIUS:
                    return 'YEREL_ALAN_SINIRI', distance
                self.publish(linear=LINEAR_SPEED)
            return 'ILERI_ZAMAN_ASIMI', distance
        finally:
            self.stop()
            self.spin_for(0.20)


def dummy_candidates(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (3, 130, 65), (26, 255, 255))
    head = cv2.inRange(hsv, (5, 35, 65), (28, 150, 255))
    orange[int(image.shape[0] * 0.86):] = 0
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        if cv2.contourArea(contour) < 8:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        x1, y1 = max(0, x - 25), max(0, y - 22)
        x2, y2 = min(image.shape[1], x + w + 25), min(image.shape[0], y + h + 22)
        nearby = head[y1:y2, x1:x2].copy()
        nearby[y - y1:y - y1 + h, x - x1:x - x1 + w] = 0
        if cv2.countNonZero(nearby) >= 6:
            found.append([int(x), int(y), int(w), int(h)])
    return found


def inspect(node, detector, folder, index, angle, records):
    node.spin_for(0.20)
    if not node.wait_ready():
        print('Goruntu sensorleri: ' + node.sensor_report(), flush=True)
        return 'SENSOR_EKSIK'
    frame = node.image.copy()
    detected = detector.predict(frame, classes=[0], conf=0.25, imgsz=320, device='cpu', verbose=False)
    decorated = frame.copy()
    people = []
    for coords, conf in zip(detected[0].boxes.xyxy.cpu().numpy(), detected[0].boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = (int(v) for v in coords)
        people.append([x1, y1, x2, y2, round(float(conf), 3)])
        cv2.rectangle(decorated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    candidates = dummy_candidates(frame)
    for x, y, w, h in candidates:
        cv2.rectangle(decorated, (x, y), (x + w, y + h), (0, 255, 255), 2)
    filename = f'adim_{index:02d}_aci_{angle:03d}.png'
    cv2.imwrite(str(folder / filename), decorated)
    pose = node.pose
    records.append({'adim': index, 'aci': angle, 'konum': [round(pose[0], 3), round(pose[1], 3), round(math.degrees(pose[2]), 2)], 'yolo': people, 'maket_adayi': candidates, 'dosya': filename})
    print(f'Kamera {index:02d} / {angle:03d}°: YOLO={len(people)}, maket_adayi={len(candidates)}, X={pose[0]:.2f}, Y={pose[1]:.2f}', flush=True)
    if people or candidates:
        return 'GORSEL_ADAY_DOGRULANMALI'
    return 'TEMIZ'


def panorama(node, detector, folder, index, records):
    for sector in range(8):
        if sector:
            status = node.turn(45)
            if status != 'OK':
                return status
        state = inspect(node, detector, folder, index, sector * 45, records)
        if state != 'TEMIZ':
            return state
    return node.turn(45)


def old_positions(root, current):
    paths = sorted((root / 'runs' / 'victim_search').glob('otonom_kesif_v[23]_*/rapor.json'))
    for path in reversed(paths):
        try:
            result = json.loads(path.read_text(encoding='utf-8'))
            points = [m.get('konum') for m in result.get('adimlar', [])]
            if not points:
                points = [m.get('konum') for m in result.get('hareketler', [])]
            positions = [(float(p[0]), float(p[1])) for p in points if p is not None and len(p) >= 2]
            if positions and math.hypot(positions[-1][0] - current[0], positions[-1][1] - current[1]) <= 0.85:
                return positions, str(path)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue
    return [], None


def select_direction(node, history, headings):
    x, y, yaw = node.pose
    options = [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]
    scores = []
    for angle in options:
        clearance = node.measure(angle, 13)
        if clearance is None or clearance < START_CLEARANCE + 0.30:
            continue
        new_yaw = wrap(yaw + math.radians(angle))
        room = min(2.4, max(0.5, clearance - STOP_DISTANCE - 0.25))
        projections = [(x + dist * math.cos(new_yaw), y + dist * math.sin(new_yaw)) for dist in (0.6, 1.2, room)]
        if any(math.hypot(px, py) > MAX_LOCAL_RADIUS for px, py in projections):
            continue
        novel = []
        for px, py in projections:
            nearest = min((math.hypot(px - hx, py - hy) for hx, hy in history), default=2.0)
            novel.append(min(2.0, nearest))
        novelty = (novel[0] + novel[1] + 1.6 * novel[2]) / 3.6
        heading_repetition = sum(max(0.0, math.cos(wrap(new_yaw - old_yaw))) for old_yaw in headings[-5:]) / 5.0
        score = 2.4 * novelty + 0.14 * min(clearance, 6.0) - 0.004 * abs(angle) - 1.3 * heading_repetition + (0.10 if angle > 0 else 0.0)
        scores.append((score, angle, clearance, round(novelty, 2)))
    if not scores:
        return None
    scores.sort(key=lambda item: item[0], reverse=True)
    return scores[0]


def main():
    root = Path.home() / 'rescue_ugv'
    folder = root / 'runs' / 'victim_search' / ('otonom_kesif_v3_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Explorer()
    status = 'BASLATILAMADI'
    records = []
    moves = []
    history = []
    headings = []
    start = time.monotonic()
    try:
        if not node.wait_ready(12.0):
            status = 'SENSOR_EKSIK'
            print('Sensorler: ' + node.sensor_report(), flush=True)
            return
        if node.count_subscribers('/rescue_ugv/cmd_vel_request') < 1 or node.count_publishers('/model/rescue_ugv/cmd_vel') < 1:
            status = 'WATCHDOG_BAGLANTISI_YOK'
            return
        model_path = root / 'yolo11n.pt'
        if not model_path.is_file():
            status = 'YOLO_MODEL_DOSYASI_YOK'
            return
        detector = YOLO(str(model_path))
        previous, origin_path = old_positions(root, node.pose)
        if previous:
            history.extend(previous)
            headings.extend(math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(previous[:-1], previous[1:]) if math.hypot(b[0] - a[0], b[1] - a[1]) > 0.05)
        print('=== RESCUE-UGV OTONOM KESIF V3 ===', flush=True)
        print('Alan taramasi: her 4 adimda 360 derece panorama, farkli koridor secimi, maksimum 20 adim', flush=True)
        print('Kamera algilamasi disinda kazazede koordinati kullanilmiyor.', flush=True)
        print('Onceki yol hafizasi: ' + (f'{len(previous)} konum' if previous else 'yok'), flush=True)
        print('Gazebo ve Watchdog acik kalmali; hareket icin baska program calistirma.', flush=True)
        status = 'ADIM_LIMITI'
        for step in range(MAX_STEPS + 1):
            if time.monotonic() - start > MAX_MISSION_SECONDS:
                status = 'SURE_LIMITI'
                break
            node.stop()
            if not node.wait_ready():
                status = 'SENSOR_KESILDI'
                break
            history.append(tuple(node.pose[:2]))
            if step % PANORAMA_EVERY == 0:
                print(f'Panorama: {step}. adimda 360 derece tarama', flush=True)
                state = panorama(node, detector, folder, step, records)
            else:
                state = inspect(node, detector, folder, step, 0, records)
            if state != 'TEMIZ' and state != 'OK':
                status = state
                break
            if step == MAX_STEPS:
                break
            if not node.wait_ready():
                status = 'SENSOR_KESILDI'
                break
            choice = select_direction(node, history, headings)
            if choice is None:
                status = 'GUVENLI_YON_YOK'
                break
            score, direction, clearance, novelty = choice
            print(f'Adim {step + 1}/{MAX_STEPS}: yon={direction:+}°, LiDAR={clearance:.2f} m, yenilik={novelty:.2f}', flush=True)
            state = node.turn(direction)
            if state != 'OK':
                status = state
                break
            heading = node.pose[2]
            move_status, distance = node.move()
            headings.append(heading)
            moves.append({'adim': step + 1, 'yon_deg': direction, 'sonuc': move_status, 'ilerleme_m': round(distance, 3), 'konum': list(node.pose) if node.pose is not None else None})
            print(f'Hareket: {move_status}, ileri={distance:.2f} m, X={node.pose[0]:.2f}, Y={node.pose[1]:.2f}', flush=True)
            if move_status != 'OK':
                status = move_status
                break
    except KeyboardInterrupt:
        status = 'KULLANICI_DURDURDU'
    except Exception as exc:
        status = 'HATA'
        print(f'{type(exc).__name__}: {exc}', flush=True)
    finally:
        node.stop()
        output = {'durum': status, 'goruntu_ile_kazazede_dogrulandi': False, 'gazebo_gercek_kazazede_koordinati_kullanildi': False, 'onceki_yol_nokta_sayisi': max(0, len(history) - len(moves) - 1), 'hareketler': moves, 'goruntuler': records, 'sure_s': round(time.monotonic() - start, 1)}
        (folder / 'rapor.json').write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
        print('SONUC: ' + status, flush=True)
        print('RAPOR: ' + str(folder / 'rapor.json'), flush=True)
        print('GORUNTULER: ' + str(folder), flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
