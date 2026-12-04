import math
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan
from ultralytics import YOLO

class Scanner(Node):
    def __init__(self):
        super().__init__('victim_visual_scan_360')
        self.pub = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10)
        self.create_subscription(Image, '/rescue_ugv/camera', self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.image = None
        self.yaw = None
        self.scan_ok = False
        self.image_time = 0.0
        self.scan_time = 0.0
        self.odom_time = 0.0

    def on_image(self, msg):
        encoding = msg.encoding.lower()
        conversions = {'rgb8': (3, cv2.COLOR_RGB2BGR), 'bgr8': (3, None), 'rgba8': (4, cv2.COLOR_RGBA2BGR), 'bgra8': (4, cv2.COLOR_BGRA2BGR)}
        if encoding not in conversions:
            return
        channels, conversion = conversions[encoding]
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if data.size < msg.step * msg.height or msg.step < msg.width * channels:
            return
        frame = data[:msg.step * msg.height].reshape(msg.height, msg.step)[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        self.image = cv2.cvtColor(frame, conversion) if conversion is not None else frame.copy()
        self.image_time = time.monotonic()

    def on_scan(self, msg):
        values = np.asarray(msg.ranges, dtype=np.float32)
        self.scan_ok = bool(np.any(np.isfinite(values) & (values >= msg.range_min) & (values <= msg.range_max)))
        self.scan_time = time.monotonic()

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_time = time.monotonic()

    def command(self, speed):
        msg = Twist()
        msg.angular.z = speed
        self.pub.publish(msg)


def search_colors(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    torso = cv2.inRange(hsv, (3, 130, 65), (26, 255, 255))
    head = cv2.inRange(hsv, (5, 35, 65), (28, 150, 255))
    height, width = torso.shape
    torso[int(height * 0.85):] = 0
    contours, _ = cv2.findContours(torso, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 6:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        x1, y1 = max(0, x - 28), max(0, y - 22)
        x2, y2 = min(width, x + w + 28), min(height, y + h + 22)
        near_head = head[y1:y2, x1:x2].copy()
        near_head[y - y1:y - y1 + h, x - x1:x - x1 + w] = 0
        if cv2.countNonZero(near_head) >= 6:
            candidates.append((x, y, w, h, float(area)))
    return candidates


def main():
    rclpy.init()
    node = Scanner()
    folder = Path.home() / 'rescue_ugv' / 'runs' / 'victim_search' / ('scan360_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    turned = 0.0
    reason = 'UNKNOWN'
    try:
        start = time.monotonic()
        while time.monotonic() - start < 12:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if node.yaw is not None and node.image is not None and node.scan_ok and now - node.image_time < 2 and now - node.scan_time < 2 and now - node.odom_time < 2:
                break
        else:
            reason = 'SENSOR_MISSING'
            print('Sensör verisi eksik: kamera, LiDAR ve odometri gerekli')
            return
        frames.append((0, node.image.copy()))
        previous = node.yaw
        next_angle = 15
        beginning = time.monotonic()
        while turned < 2 * math.pi - math.radians(5) and time.monotonic() - beginning < 55:
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            if not node.scan_ok or now - node.scan_time > 2 or now - node.image_time > 2 or now - node.odom_time > 2:
                reason = 'SENSOR_TIMEOUT'
                break
            delta = math.atan2(math.sin(node.yaw - previous), math.cos(node.yaw - previous))
            turned += abs(delta)
            previous = node.yaw
            if math.degrees(turned) >= next_angle:
                frames.append((next_angle, node.image.copy()))
                print(f'Tarama: {next_angle} derece')
                next_angle += 15
            if now - beginning > 10 and turned < 0.06:
                reason = 'NO_ROTATION_WATCHDOG_OR_DRIVE'
                break
            node.command(-0.22)
            time.sleep(0.08)
        else:
            reason = 'SCAN_COMPLETED' if turned >= 2 * math.pi - math.radians(5) else 'SCAN_TIMEOUT'
    finally:
        for _ in range(8):
            node.command(0.0)
            rclpy.spin_once(node, timeout_sec=0.05)
        node.destroy_node()
        rclpy.shutdown()
    print(f'Tarama sonucu: {reason}; donus: {math.degrees(turned):.1f} derece')
    if not frames:
        return
    model = YOLO(str(Path.home() / 'rescue_ugv' / 'yolo11n.pt'))
    tiles = []
    for angle, frame in frames:
        results = model.predict(frame, classes=[0], conf=0.20, imgsz=320, device='cpu', verbose=False)
        boxes = results[0].boxes
        people = 0 if boxes is None else len(boxes)
        candidates = search_colors(frame)
        labeled = frame.copy()
        for x, y, w, h, area in candidates:
            cv2.rectangle(labeled, (x, y), (x + w, y + h), (0, 255, 255), 2)
        if boxes is not None:
            for xyxy in boxes.xyxy.cpu().numpy().astype(int):
                x1, y1, x2, y2 = xyxy
                cv2.rectangle(labeled, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(labeled, f'{angle:03d} deg | YOLO {people} | maket {len(candidates)}', (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(labeled)
        image_path = folder / f'angle_{angle:03d}.png'
        cv2.imwrite(str(image_path), labeled)
        if people or candidates:
            print(f'ADAY: {angle} derece | YOLO insan={people} | renkli maket adayi={len(candidates)} | {image_path}')
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    montage = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(folder / 'montaj.jpg'), montage)
    print(f'Goruntuler: {folder}')
    print(f'Montaj: {folder / "montaj.jpg"}')

if __name__ == '__main__':
    main()
