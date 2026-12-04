import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry


class SensorMonitor(Node):
    def __init__(self):
        super().__init__('rescue_lidar_yon_analizi')
        self.scan = None
        self.odom = None
        self.scan_stamp = 0.0
        self.odom_stamp = 0.0
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)

    def on_scan(self, msg):
        self.scan = msg
        self.scan_stamp = time.monotonic()

    def on_odom(self, msg):
        self.odom = msg
        self.odom_stamp = time.monotonic()


def main():
    rclpy.init()
    node = SensorMonitor()
    try:
        started = time.monotonic()
        while time.monotonic() - started < 10.0:
            rclpy.spin_once(node, timeout_sec=0.2)
            now = time.monotonic()
            if node.scan is not None and node.odom is not None and now - node.scan_stamp < 1.0 and now - node.odom_stamp < 1.0:
                break
        else:
            print('HATA: LiDAR veya odometri verisi gelmedi. Robot hareket ettirilmedi.')
            return

        msg = node.scan
        pose = node.odom.pose.pose
        q = pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        print('=== RESCUE-UGV LIDAR YON ANALIZI ===')
        print(f'Odometri X={pose.position.x:.2f} m, Y={pose.position.y:.2f} m, Yon={yaw:.1f} derece')
        print(f'LiDAR isin sayisi: {len(msg.ranges)} | olcum araligi: {msg.range_min:.2f}-{msg.range_max:.2f} m')
        angles = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
        angles = (angles + np.pi) % (2 * np.pi) - np.pi
        ranges = np.asarray(msg.ranges, dtype=float)
        valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        valid |= np.isposinf(ranges)
        distances = np.where(np.isposinf(ranges), msg.range_max, ranges)
        names = [('ON', 0), ('SOL_ON', 45), ('SOL', 90), ('SOL_ARKA', 135), ('ARKA', 180), ('SAG_ARKA', -135), ('SAG', -90), ('SAG_ON', -45)]
        for name, deg in names:
            center = math.radians(deg)
            diff = (angles - center + np.pi) % (2 * np.pi) - np.pi
            mask = (np.abs(diff) <= math.radians(17.5)) & valid
            sector = distances[mask]
            if len(sector) < 3:
                print(f'{name:10s}: VERI_YOK')
            else:
                low = np.percentile(sector, 10)
                minimum = np.min(sector)
                free = 100 * np.mean(sector >= 1.25)
                print(f'{name:10s}: yakin_en_gel={minimum:.2f} m | yuzde10={low:.2f} m | 1.25m_acik={free:.0f}% | isin={len(sector)}')
        print('Robot hareket ettirilmedi. Bu olcum tek bir anlik goruntudur.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
