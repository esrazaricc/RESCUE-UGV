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


class RescueStep(Node):
    def __init__(self):
        super().__init__('rescue_guvenli_ileri_testi')
        self.publisher = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Image, '/rescue_ugv/camera', self.on_image, qos_profile_sensor_data)
        self.scan = None
        self.pose = None
        self.image = None
        self.scan_time = 0.0
        self.odom_time = 0.0
        self.image_time = 0.0

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = time.monotonic()

    def on_odom(self, msg):
        p = msg.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.position.x, p.position.y, yaw)
        self.odom_time = time.monotonic()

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
        array = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.step < msg.width * channels or array.size < msg.step * msg.height:
            return
        array = array[:msg.step * msg.height].reshape(msg.height, msg.step)
        frame = array[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
        self.image = cv2.cvtColor(frame, conversion) if conversion is not None else frame.copy()
        self.image_time = time.monotonic()

    def fresh(self):
        now = time.monotonic()
        return (
            self.scan is not None and self.pose is not None and self.image is not None
            and now - self.scan_time < 1.5
            and now - self.odom_time < 1.5
            and now - self.image_time < 1.5
        )

    def front_distance(self):
        if self.scan is None:
            return None
        msg = self.scan
        distances = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(distances.size) * msg.angle_increment
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        selected = np.abs(angles) <= math.radians(25.0)
        values = distances[selected]
        if values.size < 10:
            return None
        valid = ((np.isfinite(values) & (values >= msg.range_min) & (values <= msg.range_max)) | np.isposinf(values))
        if np.count_nonzero(valid) < max(10, int(0.8 * values.size)):
            return None
        clean = np.where(np.isposinf(values[valid]), msg.range_max, values[valid])
        return float(np.min(clean))

    def command(self, linear):
        msg = Twist()
        msg.linear.x = linear
        self.publisher.publish(msg)

    def stop(self):
        for _ in range(12):
            self.command(0.0)
            rclpy.spin_once(self, timeout_sec=0.06)


def norm_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def main():
    root = Path.home() / 'rescue_ugv'
    output = root / 'runs' / 'victim_search' / ('guvenli_adim_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    output.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = RescueStep()
    initial = None
    last = None
    status = 'BASLATILAMADI'
    front_start = None
    front_end = None
    traveled = 0.0
    max_forward = 0.40
    try:
        ready_deadline = time.monotonic() + 12.0
        while time.monotonic() < ready_deadline:
            rclpy.spin_once(node, timeout_sec=0.12)
            if node.fresh():
                break
        if not node.fresh():
            status = 'SENSOR_VERISI_EKSIK'
            print('HATA: Kamera, LiDAR veya odometri verisi eksik. Hareket yok.')
            return
        if node.count_subscribers('/rescue_ugv/cmd_vel_request') < 1:
            status = 'WATCHDOG_BAGLANTISI_YOK'
            print('HATA: Watchdog hareket istegi dinlemiyor. Hareket yok.')
            return
        if node.count_publishers('/model/rescue_ugv/cmd_vel') < 1:
            status = 'WATCHDOG_CIKISI_YOK'
            print('HATA: Watchdog cikisi gorunmuyor. Hareket yok.')
            return
        front_start = node.front_distance()
        if front_start is None:
            status = 'LIDAR_ON_VERISI_GECERSIZ'
            print('HATA: On LiDAR verisi gecersiz. Hareket yok.')
            return
        if front_start < 1.8:
            status = 'ONDE_ENGEL_VAR'
            print(f'HATA: Ondeki engel {front_start:.2f} m. Hareket yok.')
            return
        initial = node.pose
        last = initial
        cv2.imwrite(str(output / 'kamera_once.png'), node.image)
        print('=== RESCUE-UGV GUVENLI ILERI TESTI ===')
        print(f'Baslangic: X={initial[0]:.2f}, Y={initial[1]:.2f}, yon={math.degrees(initial[2]):.1f} derece')
        print(f'On LiDAR: {front_start:.2f} m')
        print('Hedef: en fazla 0.40 m ileri | Hizi: 0.10 m/s | Engele durma siniri: 1.40 m')
        print('Hareket komutlari yalnizca Safety Watchdog uzerinden gonderiliyor.')
        start = time.monotonic()
        status = 'ZAMAN_ASIMI'
        while time.monotonic() - start < 13.0:
            rclpy.spin_once(node, timeout_sec=0.08)
            if not node.fresh():
                status = 'SENSOR_KESILDI'
                break
            front = node.front_distance()
            if front is None:
                status = 'LIDAR_ON_VERISI_GECERSIZ'
                break
            front_end = front
            if front < 1.4:
                status = 'ENGEL_DURUSU'
                break
            last = node.pose
            dx = last[0] - initial[0]
            dy = last[1] - initial[1]
            traveled = math.hypot(dx, dy)
            forward = dx * math.cos(initial[2]) + dy * math.sin(initial[2])
            drift = abs(math.degrees(norm_angle(last[2] - initial[2])))
            if traveled >= max_forward or forward >= max_forward:
                status = 'HEDEFE_ULASILDI'
                break
            if drift > 12.0 or forward < -0.07:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if time.monotonic() - start > 5.0 and forward < 0.06:
                status = 'ILERLEME_YOK_WATCHDOG_VEYA_SURUS'
                break
            node.command(0.10)
        node.stop()
        settled = time.monotonic() + 1.2
        while time.monotonic() < settled:
            rclpy.spin_once(node, timeout_sec=0.08)
        last = node.pose if node.pose is not None else last
        traveled = math.hypot(last[0] - initial[0], last[1] - initial[1])
        front_end = node.front_distance()
        if node.image is not None:
            cv2.imwrite(str(output / 'kamera_sonra.png'), node.image)
        print(f'Sonuc: {status}')
        print(f'Son konum: X={last[0]:.2f}, Y={last[1]:.2f}, yon={math.degrees(last[2]):.1f} derece')
        print(f'Gercek yer degistirme: {traveled:.2f} m')
        print(f'Son on LiDAR: {front_end:.2f} m' if front_end is not None else 'Son on LiDAR: veri yok')
        print(f'Goruntuler: {output}')
    except KeyboardInterrupt:
        status = 'KULLANICI_DURDURDU'
        print('Kullanici durdurdu. Sifir hiz komutu gonderiliyor.')
    except Exception as exc:
        status = 'HATA'
        print(f'HATA: {type(exc).__name__}: {exc}')
    finally:
        node.stop()
        record = {
            'durum': status,
            'baslangic': initial,
            'son': last,
            'yer_degistirme_m': round(traveled, 3),
            'on_lidar_baslangic_m': front_start,
            'on_lidar_son_m': front_end,
            'hedef_m': max_forward
        }
        (output / 'rapor.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
