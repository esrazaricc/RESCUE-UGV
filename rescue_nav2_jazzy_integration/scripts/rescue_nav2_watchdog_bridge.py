#!/usr/bin/env python3
import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.parameter import Parameter

SOURCE = '/cmd_vel'
REQUEST = '/rescue_ugv/cmd_vel_request'
MODEL_CMD = '/model/rescue_ugv/cmd_vel'
SCAN = '/rescue_ugv/scan'
ODOM = '/model/rescue_ugv/odometry'
MAX_FORWARD = 0.30
MAX_TURN = 0.55
SENSOR_TIMEOUT = 1.2
COMMAND_TIMEOUT = 0.55


class SafetyBridge(Node):
    def __init__(self, execute):
        super().__init__('rescue_nav2_watchdog_bridge')
        self.execute = execute
        self.scan = None
        self.last_scan = 0.0
        self.last_odom = 0.0
        self.last_command = 0.0
        self.command = None
        self.last_graph_check = 0.0
        self.graph_ok = False
        self.reason = 'STARTING'
        self.create_subscription(LaserScan, SCAN, self.on_scan, 10)
        self.create_subscription(Odometry, ODOM, self.on_odom, 10)
        self.create_subscription(Twist, SOURCE, self.on_command, 10)
        self.publisher = self.create_publisher(Twist, REQUEST, 10) if execute else None

    def on_scan(self, msg):
        self.scan = msg
        self.last_scan = time.monotonic()

    def on_odom(self, msg):
        self.last_odom = time.monotonic()

    def on_command(self, msg):
        self.command = msg
        self.last_command = time.monotonic()

    def graph_check(self):
        sources = self.get_publishers_info_by_topic(SOURCE)
        source_ok = len(sources) == 1 and sources[0].node_name == 'collision_monitor'
        self.graph_ok = (
            source_ok
            and self.count_publishers('/clock') == 1
            and self.count_subscribers(REQUEST) == 1
            and self.count_publishers(REQUEST) == (1 if self.execute else 0)
            and self.count_publishers(MODEL_CMD) == 1
            and self.count_subscribers(MODEL_CMD) >= 1
            and self.count_publishers(SCAN) == 1
            and self.count_publishers(ODOM) == 1
        )
        self.last_graph_check = time.monotonic()
        if not source_ok:
            self.reason = 'CMD_VEL_KAYNAGI_COLLISION_MONITOR_DEGIL'
        elif not self.graph_ok:
            self.reason = 'WATCHDOG_VEYA_ROS_YAYINCI_SAYISI_UYUSMUYOR'
        return self.graph_ok

    def sensors_fresh(self):
        now = time.monotonic()
        return (
            self.scan is not None
            and now - self.last_scan < SENSOR_TIMEOUT
            and now - self.last_odom < SENSOR_TIMEOUT
        )

    def command_safe(self):
        if not self.graph_ok:
            return None, self.reason
        if not self.sensors_fresh():
            return None, 'SENSOR_ESKI_VEYA_EKSIK'
        if self.command is None or time.monotonic() - self.last_command > COMMAND_TIMEOUT:
            return None, 'NAV2_KOMUT_BEKLENIYOR'
        cmd = self.command
        fields = (cmd.linear.x, cmd.linear.y, cmd.linear.z, cmd.angular.x, cmd.angular.y, cmd.angular.z)
        if not all(math.isfinite(v) for v in fields):
            return None, 'KOMUT_GECERSIZ'
        if any(abs(v) > 0.001 for v in (cmd.linear.y, cmd.linear.z, cmd.angular.x, cmd.angular.y)):
            return None, 'DIFERANSIYEL_SURUS_DISI_KOMUT'
        if cmd.linear.x < -0.001:
            if __import__('os').getenv('RESCUE_SIM_BACKUP') != '1':
                return None, 'GERI_HAREKET_KAPALI'
            if abs(cmd.angular.z) > 0.01:
                return None, 'GERI_DONUS_YASAK'
        if cmd.linear.x > MAX_FORWARD + 0.01 or abs(cmd.angular.z) > MAX_TURN + 0.01:
            return None, 'NAV2_HIZ_SINIRI_ASILDI'
        output = Twist()
        output.linear.x = max(-0.06 if __import__('os').getenv('RESCUE_SIM_BACKUP') == '1' else 0.0, min(MAX_FORWARD, cmd.linear.x))
        output.angular.z = max(-MAX_TURN, min(MAX_TURN, cmd.angular.z))
        return output, 'ILETILDI'

    def send_stop(self):
        if self.publisher is not None:
            self.publisher.publish(Twist())

    def print_status(self):
        now = time.monotonic()
        s = now - self.last_scan if self.last_scan else None
        o = now - self.last_odom if self.last_odom else None
        pubs = self.get_publishers_info_by_topic(SOURCE)
        print('Kaynak:', [(p.node_name, p.node_namespace) for p in pubs], flush=True)
        print('Clock:', self.count_publishers('/clock'), '| lidar:', self.count_publishers(SCAN), '| odom:', self.count_publishers(ODOM), flush=True)
        print('Watchdog request: publisher', self.count_publishers(REQUEST), 'subscriber', self.count_subscribers(REQUEST), flush=True)
        print('Model cmd: publisher', self.count_publishers(MODEL_CMD), 'subscriber', self.count_subscribers(MODEL_CMD), flush=True)
        print('Sensor yaslari:', None if s is None else round(s, 2), None if o is None else round(o, 2), flush=True)
        graph_ok = self.graph_check()
        sensor_ok = self.sensors_fresh()
        reason = 'HAZIR' if graph_ok and sensor_ok else self.reason if not graph_ok else 'SENSOR_ESKI_VEYA_EKSIK'
        print('Sonuc:', 'BAGLANTI_UYGUN' if graph_ok and sensor_ok else 'BAGLANTI_HAZIR_DEGIL', '|', reason, flush=True)


def run_bridge(args):
    rclpy.init()
    node = SafetyBridge(args.execute_sim)
    try:
        if not args.execute_sim:
            deadline = time.monotonic() + 3.0
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            print('=== NAV2 WATCHDOG ON KONTROL / HAREKET YOK ===', flush=True)
            node.print_status()
            return
        print('=== NAV2 -> COLLISION_MONITOR -> WATCHDOG / SIMULASYON ===', flush=True)
        last_report = 0.0
        last_graph = 0.0
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.04)
            now = time.monotonic()
            if now - last_graph >= 0.7:
                node.graph_check()
                last_graph = now
            output, reason = node.command_safe()
            node.reason = reason
            if output is None:
                node.send_stop()
            else:
                node.publisher.publish(output)
            if now - last_report > 3.0:
                print(reason, '| hiz:', round(output.linear.x, 3) if output else 0.0, '| donus:', round(output.angular.z, 3) if output else 0.0, flush=True)
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        if node.publisher is not None and rclpy.ok():
            for _ in range(10):
                node.send_stop()
                rclpy.spin_once(node, timeout_sec=0.04)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_goal(args):
    if not args.execute_sim:
        raise SystemExit('Hareket hedefi icin --execute-sim gereklidir')
    if not (0.3 <= args.distance <= 1.5):
        raise SystemExit('Ileri mesafesi 0.3 ile 1.5 metre arasinda olmali')
    from rclpy.action import ActionClient
    from tf2_ros import Buffer, TransformListener
    from rclpy.time import Time
    from nav2_msgs.action import NavigateToPose

    class GoalNode(Node):
        def __init__(self):
            super().__init__('rescue_nav2_safe_goal', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
            self.action = ActionClient(self, NavigateToPose, '/navigate_to_pose')
            self.scan = None
            self.seen = 0.0
            self.create_subscription(LaserScan, SCAN, self.on_scan, 10)

        def on_scan(self, msg):
            self.scan = msg
            self.seen = time.monotonic()

    rclpy.init()
    node = GoalNode()
    goal_handle = None
    try:
        deadline = time.monotonic() + 12.0
        transform = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                transform = node.buffer.lookup_transform('map', 'rescue_ugv/chassis', Time())
            except Exception:
                pass
            if transform is not None and node.scan is not None:
                break
        if transform is None or node.scan is None or time.monotonic() - node.seen > SENSOR_TIMEOUT:
            raise RuntimeError('Taze LiDAR ve map->chassis TF alinamadi')
        bridge_pubs = node.get_publishers_info_by_topic(REQUEST)
        if len(bridge_pubs) != 1 or bridge_pubs[0].node_name != 'rescue_nav2_watchdog_bridge':
            raise RuntimeError('Tek ve aktif Nav2 Watchdog koprusu yok')
        if not node.action.wait_for_server(timeout_sec=4.0):
            raise RuntimeError('NavigateToPose action hazir degil')
        msg = node.scan
        front = []
        for i, rng in enumerate(msg.ranges):
            theta = msg.angle_min + i * msg.angle_increment
            theta = math.atan2(math.sin(theta), math.cos(theta))
            if abs(theta) <= math.radians(25):
                if math.isinf(rng) and rng > 0:
                    front.append(msg.range_max)
                elif math.isfinite(rng) and msg.range_min <= rng <= msg.range_max:
                    front.append(rng)
        if len(front) < 10 or min(front) < args.distance + 1.0:
            raise RuntimeError('On LiDAR serbest mesafesi hedef icin yeterli degil')
        p = transform.transform.translation
        q = transform.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        target = PoseStamped()
        target.header.frame_id = 'map'
        target.header.stamp = node.get_clock().now().to_msg()
        target.pose.position.x = p.x + args.distance * math.cos(yaw)
        target.pose.position.y = p.y + args.distance * math.sin(yaw)
        target.pose.orientation = q
        g = NavigateToPose.Goal()
        g.pose = target
        print('Hedef:', round(target.pose.position.x, 3), round(target.pose.position.y, 3), '| mesafe:', args.distance, '| LiDAR on:', round(min(front), 3), flush=True)
        send = node.action.send_goal_async(g)
        rclpy.spin_until_future_complete(node, send, timeout_sec=8.0)
        if not send.done():
            raise RuntimeError('Hedef gonderimi zaman asimi')
        goal_handle = send.result()
        if goal_handle is None or not goal_handle.accepted:
            raise RuntimeError('Nav2 hedefi kabul etmedi')
        result = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=50.0)
        if not result.done():
            print('Hedef zaman asimina ugradi; iptal ediliyor', flush=True)
            cancel = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=4.0)
            return
        status = result.result().status
        print('Nav2 hedef sonucu status:', status, '(4 = SUCCESS)', flush=True)
    except KeyboardInterrupt:
        if goal_handle is not None and rclpy.ok():
            cancel = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=3.0)
        print('Hedef iptal talebi gonderildi', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check', 'bridge', 'goal'], default='check')
    parser.add_argument('--execute-sim', action='store_true')
    parser.add_argument('--distance', type=float, default=0.8)
    args = parser.parse_args()
    if args.mode == 'goal':
        run_goal(args)
    else:
        if args.mode == 'check' and args.execute_sim:
            raise SystemExit('check modu hareket yayimlamaz; --execute-sim kullanma')
        if args.mode == 'bridge' and not args.execute_sim:
            raise SystemExit('bridge modunda --execute-sim gereklidir')
        run_bridge(args)


if __name__ == '__main__':
    main()
