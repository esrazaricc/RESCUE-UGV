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


MAX_STEPS = 12
STEP_METERS = 0.38
LINEAR_SPEED = 0.10
ANGULAR_SPEED = 0.22
STOP_DISTANCE = 1.50
START_CLEARANCE = 1.85
MAX_MISSION_SECONDS = 260


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Explorer(Node):
    def __init__(self):
        super().__init__('rescue_otonom_kesif_v2')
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
        conversions = {
            'rgb8': (3, cv2.COLOR_RGB2BGR),
            'bgr8': (3, None),
            'rgba8': (4, cv2.COLOR_RGBA2BGR),
            'bgra8': (4, cv2.COLOR_BGRA2BGR)
        }
        encoding = msg.encoding.lower()
        if encoding not in conversions:
            return
        channels, conversion = conversions[encoding]
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.step < msg.width * channels or data.size < msg.step * msg.height:
            return
        image = data[:msg.step * msg.height].reshape(msg.height, msg.step)[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        self.image = cv2.cvtColor(image, conversion) if conversion is not None else image.copy()
        self.timestamps['image'] = time.monotonic()

    def ready(self):
        now = time.monotonic()
        return self.scan is not None and self.pose is not None and self.image is not None and all(now - t < 1.5 for t in self.timestamps.values())

    def wait_ready(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.10)
            if self.ready():
                return True
        return False

    def sensor_report(self):
        now = time.monotonic()
        samples = {'scan': self.scan, 'odom': self.pose, 'image': self.image}
        return ', '.join(f'{name}={"YOK" if samples[name] is None else f"{now - self.timestamps[name]:.2f}s"}' for name in ('scan', 'odom', 'image'))

    def measure(self, angle_degrees, half_width=18):
        if self.scan is None:
            return None
        msg = self.scan
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        if not ranges.size or msg.angle_increment == 0:
            return None
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment
        diff = (angles - math.radians(angle_degrees) + math.pi) % (2 * math.pi) - math.pi
        selected = ranges[np.abs(diff) <= math.radians(half_width)]
        if selected.size < 8:
            return None
        valid = np.isposinf(selected) | (np.isfinite(selected) & (selected >= msg.range_min) & (selected <= msg.range_max))
        if np.count_nonzero(valid) < int(0.8 * selected.size):
            return None
        cleaned = np.where(np.isposinf(selected[valid]), msg.range_max, selected[valid])
        return float(np.min(cleaned))

    def around_minimum(self):
        if self.scan is None:
            return None
        msg = self.scan
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        valid = np.isposinf(ranges) | (np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max))
        if not ranges.size or np.count_nonzero(valid) < int(0.8 * ranges.size):
            return None
        clean = np.where(np.isposinf(ranges[valid]), msg.range_max, ranges[valid])
        return float(np.min(clean))

    def publish(self, linear=0.0, angular=0.0):
        command = Twist()
        command.linear.x = float(linear)
        command.angular.z = float(angular)
        self.cmd.publish(command)

    def stop(self):
        for _ in range(10):
            self.publish()
            rclpy.spin_once(self, timeout_sec=0.05)

    def spin_for(self, duration):
        until = time.monotonic() + duration
        while time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=0.06)

    def turn(self, relative_degrees):
        if not self.wait_ready():
            print('Donus oncesi sensorler: ' + self.sensor_report(), flush=True)
            return 'SENSOR_EKSIK'
        if abs(relative_degrees) < 3:
            return 'OK'
        initial = self.pose[2]
        target = wrap(initial + math.radians(relative_degrees))
        start = time.monotonic()
        limit = max(8.0, abs(relative_degrees) / 8.0 + 6.0)
        try:
            while time.monotonic() - start < limit:
                rclpy.spin_once(self, timeout_sec=0.06)
                if not self.ready():
                    return 'SENSOR_KESILDI'
                distance = self.around_minimum()
                if distance is None or distance < 0.85:
                    return 'DONUS_GUVENLI_DEGIL'
                error = wrap(target - self.pose[2])
                if abs(error) < math.radians(3):
                    return 'OK'
                if time.monotonic() - start > 5.0 and abs(wrap(self.pose[2] - initial)) < math.radians(4):
                    return 'DONUS_YOK'
                speed = min(ANGULAR_SPEED, max(0.10, abs(error) * 0.65))
                self.publish(angular=math.copysign(speed, error))
            return 'DONUS_ZAMAN_ASIMI'
        finally:
            self.stop()
            self.spin_for(0.25)

    def move(self):
        if not self.wait_ready():
            print('Ilerleme oncesi sensorler: ' + self.sensor_report(), flush=True)
            return 'SENSOR_EKSIK', 0.0
        before = self.measure(0, 25)
        if before is None or before < START_CLEARANCE:
            return 'ON_KAPALI', 0.0
        origin = self.pose
        start = time.monotonic()
        moved = 0.0
        try:
            while time.monotonic() - start < 11.0:
                rclpy.spin_once(self, timeout_sec=0.06)
                if not self.ready():
                    return 'SENSOR_KESILDI', moved
                front = self.measure(0, 25)
                if front is None:
                    return 'LIDAR_GECERSIZ', moved
                if front < STOP_DISTANCE:
                    return 'ENGEL_DURUSU', moved
                x, y, yaw = self.pose
                dx = x - origin[0]
                dy = y - origin[1]
                moved = dx * math.cos(origin[2]) + dy * math.sin(origin[2])
                if moved >= STEP_METERS:
                    return 'OK', moved
                if abs(wrap(yaw - origin[2])) > math.radians(10) or moved < -0.08:
                    return 'BEKLENMEYEN_HAREKET', moved
                if time.monotonic() - start > 5.0 and moved < 0.05:
                    return 'ILERLEME_YOK', moved
                self.publish(linear=LINEAR_SPEED)
            return 'ILERI_ZAMAN_ASIMI', moved
        finally:
            self.stop()
            self.spin_for(0.25)


def dummy_candidates(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (3, 130, 65), (26, 255, 255))
    head = cv2.inRange(hsv, (5, 35, 65), (28, 150, 255))
    orange[int(frame.shape[0] * 0.86):] = 0
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 8:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        x1, y1 = max(0, x - 25), max(0, y - 22)
        x2, y2 = min(frame.shape[1], x + w + 25), min(frame.shape[0], y + h + 22)
        around = head[y1:y2, x1:x2].copy()
        around[y - y1:y - y1 + h, x - x1:x - x1 + w] = 0
        if cv2.countNonZero(around) >= 6:
            found.append([int(x), int(y), int(w), int(h)])
    return found


def look(node, model, folder, index, view, records):
    node.spin_for(0.25)
    if not node.ready():
        return 'SENSOR_KESILDI'
    frame = node.image.copy()
    results = model.predict(frame, classes=[0], conf=0.25, imgsz=320, device='cpu', verbose=False)
    annotated = frame.copy()
    people = []
    boxes = results[0].boxes
    if boxes is not None:
        for coords, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in coords)
            people.append([x1, y1, x2, y2, round(float(confidence), 3)])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    dummy = dummy_candidates(frame)
    for x, y, w, h in dummy:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)
    file = f'konum_{index:02d}_{view}.png'
    cv2.imwrite(str(folder / file), annotated)
    pose = node.pose
    records.append({'adim': index, 'gorunum': view, 'konum': [round(pose[0], 3), round(pose[1], 3), round(math.degrees(pose[2]), 1)], 'person_adaylari': people, 'maket_adaylari': dummy, 'gorsel': file})
    print(f'Goruntu {index:02d}/{view}: YOLO={len(people)}, maket_adayi={len(dummy)}, X={pose[0]:.2f}, Y={pose[1]:.2f}', flush=True)
    if people or dummy:
        return 'GORSEL_ADAY_DOGRULANMALI'
    return 'TEMIZ'


def choose_direction(node, visited):
    options = [0, 30, -30, 60, -60, 90, -90, 125, -125]
    scores = []
    x, y, yaw = node.pose
    for angle in options:
        clearance = node.measure(angle, 15)
        if clearance is None or clearance < START_CLEARANCE + 0.25:
            continue
        future_yaw = yaw + math.radians(angle)
        future = (x + math.cos(future_yaw) * 0.75, y + math.sin(future_yaw) * 0.75)
        visit_distance = min((math.hypot(future[0] - px, future[1] - py) for px, py in visited), default=1.0)
        novelty = min(visit_distance, 1.0)
        score = min(clearance, 6.0) - 0.035 * abs(angle) + 0.7 * novelty
        scores.append((score, angle, clearance))
    if not scores:
        return None
    scores.sort(reverse=True)
    return scores[0]


def main():
    root = Path.home() / 'rescue_ugv'
    folder = root / 'runs' / 'victim_search' / ('otonom_kesif_v2_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Explorer()
    status = 'BASLATILAMADI'
    checks = []
    moves = []
    visited = []
    started = time.monotonic()
    model_path = root / 'yolo11n.pt'
    try:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and not node.ready():
            rclpy.spin_once(node, timeout_sec=0.10)
        if not node.ready():
            print('Ilk sensor kontrolu: ' + node.sensor_report(), flush=True)
            status = 'SENSOR_EKSIK'
            return
        if node.count_subscribers('/rescue_ugv/cmd_vel_request') < 1 or node.count_publishers('/model/rescue_ugv/cmd_vel') < 1:
            status = 'WATCHDOG_BAGLANTISI_YOK'
            return
        if not model_path.is_file():
            status = 'YOLO_MODEL_DOSYASI_YOK'
            return
        model = YOLO(str(model_path))
        print('=== RESCUE-UGV OTONOM KESIF V2 ===', flush=True)
        print(f'Maksimum {MAX_STEPS} adim, her adim {STEP_METERS:.2f} m; sadece Watchdog uzerinden hareket', flush=True)
        print('Ctrl+C ile durdurabilirsin. Goruntu adaylari kesin kazazede degildir.', flush=True)
        status = 'ADIM_LIMITI'
        for step in range(MAX_STEPS + 1):
            if time.monotonic() - started > MAX_MISSION_SECONDS:
                status = 'SURE_LIMITI'
                break
            node.stop()
            if not node.ready():
                status = 'SENSOR_KESILDI'
                break
            visited.append(node.pose[:2])
            result = look(node, model, folder, step, 'on', checks)
            if result != 'TEMIZ':
                status = result
                break
            if step > 0 and step % 2 == 0:
                turn_status = node.turn(40)
                if turn_status != 'OK':
                    status = turn_status
                    break
                result = look(node, model, folder, step, 'sol', checks)
                if result != 'TEMIZ':
                    status = result
                    break
                turn_status = node.turn(-80)
                if turn_status != 'OK':
                    status = turn_status
                    break
                result = look(node, model, folder, step, 'sag', checks)
                if result != 'TEMIZ':
                    status = result
                    break
                turn_status = node.turn(40)
                if turn_status != 'OK':
                    status = turn_status
                    break
            if step == MAX_STEPS:
                break
            if not node.wait_ready():
                print('Goruntu analizinden sonra sensorler: ' + node.sensor_report(), flush=True)
                status = 'SENSOR_KESILDI'
                break
            selection = choose_direction(node, visited)
            if selection is None:
                status = 'GUVENLI_YON_YOK'
                break
            score, direction, clearance = selection
            print(f'Adim {step + 1}/{MAX_STEPS}: yon {direction:+} derece, lidar {clearance:.2f} m', flush=True)
            turn_status = node.turn(direction)
            if turn_status != 'OK':
                status = turn_status
                break
            result, traveled = node.move()
            moves.append({'adim': step + 1, 'yon_deg': direction, 'sonuc': result, 'ilerleme_m': round(traveled, 3), 'konum': list(node.pose) if node.pose else None})
            print(f'Hareket: {result}, ileri {traveled:.2f} m', flush=True)
            if result != 'OK':
                status = result
                break
    except KeyboardInterrupt:
        status = 'KULLANICI_DURDURDU'
        print('Kullanici durdurdu.', flush=True)
    except Exception as exc:
        status = 'HATA'
        print(f'{type(exc).__name__}: {exc}', flush=True)
    finally:
        node.stop()
        report = {'durum': status, 'gorsel_dogrulama': status == 'GORSEL_ADAY_DOGRULANMALI', 'adimlar': moves, 'goruntuler': checks, 'gazebo_gercek_kazazede_koordinati_kullanildi': False, 'sure_s': round(time.monotonic() - started, 1)}
        (folder / 'rapor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'SONUC: {status}', flush=True)
        print(f'RAPOR: {folder / "rapor.json"}', flush=True)
        print(f'GORUNTULER: {folder}', flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
