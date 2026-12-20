"""Typed ROS subscribers for room startup. Never waits on simulation time."""
import argparse
import sys
import time


class ClockCheck:
    def __init__(self):
        self.first = None
        self.latest = None

    def update(self, t):
        if self.first is None or t < self.latest:
            self.first = t
        self.latest = t
        return t > self.first


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['sensors', 'map'])
    phase = p.parse_args().phase
    import rclpy
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid

    rclpy.init(args=[])
    node = rclpy.create_node('rescue_min_ready')
    topics = ['/clock', '/rescue_ugv/scan'] if phase == 'sensors' else ['/map']
    ready = set()
    check = ClockCheck()

    def mark(topic):
        if topic not in ready:
            ready.add(topic)
            print('READY', topic, flush=True)

    def clock(msg):
        if check.update(msg.clock.sec * 10**9 + msg.clock.nanosec):
            mark('/clock')

    def scan(msg):
        if len(msg.ranges):
            mark('/rescue_ugv/scan')

    def grid(msg):
        if msg.header.frame_id == 'map' and len(msg.data):
            mark('/map')

    try:
        if phase == 'sensors':
            node.create_subscription(Clock, '/clock', clock, qos_profile_sensor_data)
            node.create_subscription(LaserScan, '/rescue_ugv/scan', scan, qos_profile_sensor_data)
        else:
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(OccupancyGrid, '/map', grid, latched)
        deadline = time.monotonic() + 55
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            if len(ready) == len(topics):
                return 0
        print('NOT_READY', sorted(set(topics)-ready), 'last_clock_ns', check.latest)
        for topic in topics:
            print('PUBLISHERS', topic, [x.node_name for x in node.get_publishers_info_by_topic(topic)])
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
