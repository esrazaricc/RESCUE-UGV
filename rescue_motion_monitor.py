import time
import json

import rclpy

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rcl_interfaces.msg import Log
from rclpy.qos import qos_profile_sensor_data

from scripts.safety_watchdog_v2 import (
    analyze_scan,
    scan_points,
    trajectory_safe
)

rclpy.init()
node = rclpy.create_node("rescue_motion_monitor")

values = {}
scan_data = [None, 0.0]

topics = {
    "nav2": "/cmd_vel_nav",
    "smoother": "/cmd_vel_smoothed",
    "collision_monitor": "/cmd_vel",
}

def velocity_callback(name, msg):
    values[name] = (
        msg.linear.x,
        msg.angular.z,
        time.monotonic()
    )

def odom_callback(msg):
    velocity_callback("odom", msg.twist.twist)

def scan_callback(msg):
    scan_data[:] = [msg, time.monotonic()]

def log_callback(msg):
    if "rescue_safety_watchdog" in msg.name:
        print("WATCHDOG_STATE:", msg.msg, flush=True)

for name, topic in topics.items():
    node.create_subscription(
        Twist,
        topic,
        lambda msg, n=name: velocity_callback(n, msg),
        qos_profile_sensor_data
    )

node.create_subscription(
    Odometry,
    "/model/rescue_ugv/odometry",
    odom_callback,
    qos_profile_sensor_data
)

node.create_subscription(
    LaserScan,
    "/rescue_ugv/scan",
    scan_callback,
    qos_profile_sensor_data
)

node.create_subscription(
    Log,
    "/rosout",
    log_callback,
    10
)

def report():
    now = time.monotonic()

    result = {
        "time": round(time.time(), 2)
    }

    for name in list(topics) + ["odom"]:
        v = values.get(name)

        result[name] = (
            [round(v[0], 3), round(v[1], 3)]
            if v and now-v[2] < 1.0
            else None
        )

    scan, stamp = scan_data

    if scan is not None and now-stamp < 1.0:
        front, nearest, status = analyze_scan(scan)

        result["front_m"] = front
        result["nearest_m"] = nearest
        result["scan_status"] = status

        if status == "OK":
            points = scan_points(scan)

            result["padded_pose_free"] = trajectory_safe(
                points, 0.0, 0.0
            )

            result["forward_safe"] = trajectory_safe(
                points, 0.075, 0.0
            )

            result["left_safe"] = trajectory_safe(
                points, 0.0, 0.125
            )

            result["right_safe"] = trajectory_safe(
                points, 0.0, -0.125
            )

    print(json.dumps(result), flush=True)

node.create_timer(1.0, report)

try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
