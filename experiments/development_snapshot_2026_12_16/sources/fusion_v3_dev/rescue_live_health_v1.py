import sys
import time
import json
import math

from pathlib import Path

import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy
)

from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import Twist
from tf2_ros import Buffer, TransformListener


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def twist_values(t):
    return [
        t.linear.x,
        t.linear.y,
        t.linear.z,
        t.angular.x,
        t.angular.y,
        t.angular.z
    ]


def main():

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Node("rescue_live_health_v1")

    stats = {}
    messages = {}
    subs = []

    topics = {
        "clock": ("/clock", Clock),
        "scan": ("/rescue_ugv/scan", LaserScan),
        "odom": (
            "/model/rescue_ugv/odometry",
            Odometry
        ),
        "map": ("/map", OccupancyGrid),
        "motor": (
            "/model/rescue_ugv/cmd_vel",
            Twist
        ),
        "request": (
            "/rescue_ugv/cmd_vel_request",
            Twist
        )
    }

    def receive(name, msg):

        now = time.monotonic()
        s = stats[name]

        if s["last_rx"] is not None:
            s["max_gap_s"] = max(
                s["max_gap_s"],
                now - s["last_rx"]
            )

        s["count"] += 1
        s["last_rx"] = now

        ns = None

        if name == "clock":
            ns = stamp_ns(msg.clock)
        elif hasattr(msg, "header"):
            ns = stamp_ns(msg.header.stamp)

        if ns is not None:
            if s["last_stamp_ns"] is not None:
                if ns < s["last_stamp_ns"]:
                    s["backward"] += 1

            if s["first_stamp_ns"] is None:
                s["first_stamp_ns"] = ns

            s["last_stamp_ns"] = ns

        if name in ("motor", "request", "odom"):

            t = (
                msg.twist.twist
                if name == "odom"
                else msg
            )

            v = twist_values(t)

            if not all(math.isfinite(x) for x in v):
                s["invalid"] += 1
            else:
                s["max_linear"] = max(
                    s["max_linear"],
                    math.sqrt(sum(x*x for x in v[:3]))
                )

                s["max_angular"] = max(
                    s["max_angular"],
                    math.sqrt(sum(x*x for x in v[3:]))
                )

        messages[name] = msg

    for name, (topic, msg_type) in topics.items():

        stats[name] = {
            "count": 0,
            "last_rx": None,
            "max_gap_s": 0.0,
            "first_stamp_ns": None,
            "last_stamp_ns": None,
            "backward": 0,
            "invalid": 0,
            "max_linear": 0.0,
            "max_angular": 0.0
        }

        qos = QoSProfile(
            depth=1,
            reliability=(
                ReliabilityPolicy.RELIABLE
                if name == "map"
                else ReliabilityPolicy.BEST_EFFORT
            ),
            durability=(
                DurabilityPolicy.TRANSIENT_LOCAL
                if name == "map"
                else DurabilityPolicy.VOLATILE
            )
        )

        subs.append(
            node.create_subscription(
                msg_type,
                topic,
                lambda msg, n=name: receive(n, msg),
                qos
            )
        )

    tf_buffer = Buffer()
    listener = TransformListener(tf_buffer, node)

    print("LIVE_HEALTH_MONITOR_STARTED")

    start = time.monotonic()

    while time.monotonic() - start < 15:
        rclpy.spin_once(node, timeout_sec=0.05)

    now = time.monotonic()
    clock_ns = stats["clock"]["last_stamp_ns"]

    checks = {}

    limits = {
        "clock": 1.0,
        "scan": 0.75,
        "odom": 0.75,
        "map": 5.0,
        "motor": 0.75,
        "request": 0.75
    }

    for name, s in stats.items():

        s["last_age_s"] = (
            now - s["last_rx"]
            if s["last_rx"] is not None
            else None
        )

        s["sim_age_s"] = (
            (clock_ns - s["last_stamp_ns"]) / 1e9
            if clock_ns is not None
            and s["last_stamp_ns"] is not None
            else None
        )

        checks[name + "_fresh"] = (
            s["count"] >= 2
            and s["last_age_s"] is not None
            and s["last_age_s"] <= limits[name]
            and s["max_gap_s"] <= limits[name]
            and s["backward"] == 0
            and s["invalid"] == 0
        )

    for name in ("scan", "odom", "map"):
        age = stats[name]["sim_age_s"]
        checks[name + "_stamp_valid"] = (
            age is not None
            and -0.2 <= age <= limits[name]
        )

    checks["clock_advancing"] = (
        clock_ns is not None
        and stats["clock"]["first_stamp_ns"] is not None
        and clock_ns > stats["clock"]["first_stamp_ns"]
    )

    checks["clock_single_publisher"] = (
        node.count_publishers("/clock") == 1
    )

    motor_publishers = [
        p.node_name for p in
        node.get_publishers_info_by_topic(
            topics["motor"][0]
        )
    ]

    request_publishers = [
        p.node_name for p in
        node.get_publishers_info_by_topic(
            topics["request"][0]
        )
    ]

    checks["motor_single_watchdog"] = (
        motor_publishers == [
            "rescue_safety_watchdog_v2"
        ]
    )

    checks["request_single_gate"] = (
        request_publishers == [
            "rescue_nav2_watchdog_bridge"
        ]
    )

    checks["motor_zero"] = (
        stats["motor"]["count"] >= 2
        and stats["motor"]["invalid"] == 0
        and stats["motor"]["max_linear"] <= 1e-6
        and stats["motor"]["max_angular"] <= 1e-6
    )

    checks["odom_stationary"] = (
        stats["odom"]["count"] >= 2
        and stats["odom"]["invalid"] == 0
        and stats["odom"]["max_linear"] <= 0.01
        and stats["odom"]["max_angular"] <= 0.02
    )

    scan = messages.get("scan")

    valid_ranges = []

    if scan is not None:
        valid_ranges = [
            float(x) for x in scan.ranges
            if math.isfinite(x)
            and scan.range_min <= x <= scan.range_max
        ]

    checks["scan_has_valid_ranges"] = bool(valid_ranges)

    map_msg = messages.get("map")

    checks["map_shape_valid"] = (
        map_msg is not None
        and map_msg.info.resolution > 0
        and map_msg.info.width > 0
        and map_msg.info.height > 0
        and len(map_msg.data) ==
            map_msg.info.width * map_msg.info.height
    )

    tf_report = {}

    try:
        tf = tf_buffer.lookup_transform(
            "map",
            "rescue_ugv/chassis",
            Time()
        )

        tf_ns = stamp_ns(tf.header.stamp)

        age = (
            (clock_ns - tf_ns) / 1e9
            if clock_ns is not None
            else None
        )

        t = tf.transform.translation
        q = tf.transform.rotation

        tf_report = {
            "stamp_ns": tf_ns,
            "age_s": age,
            "xyz": [t.x, t.y, t.z],
            "quaternion": [q.x, q.y, q.z, q.w]
        }

        checks["tf_fresh"] = (
            tf_ns > 0
            and age is not None
            and -0.2 <= age <= 2.5
            and all(math.isfinite(x) for x in [
                t.x, t.y, t.z,
                q.x, q.y, q.z, q.w
            ])
        )

    except Exception as e:
        tf_report = {"error": str(e)}
        checks["tf_fresh"] = False

    passed = all(checks.values())

    report = {
        "status": (
            "LIVE_HEALTH_BASE_PASS"
            if passed
            else "LIVE_HEALTH_BASE_BLOCKED"
        ),
        "mode": "read_only_stationary_audit",
        "checks": checks,
        "failed_checks": [
            k for k, v in checks.items()
            if not v
        ],
        "streams": stats,
        "tf": tf_report,
        "scan_valid_count": len(valid_ranges),
        "scan_min_m": (
            min(valid_ranges)
            if valid_ranges
            else None
        ),
        "motor_publishers": motor_publishers,
        "request_publishers": request_publishers,
        "rgb_thermal_depth_verified": False,
        "watchdog_internal_state_verified": False,
        "live_stop_verified": False,
        "registration_validated": False,
        "motion_authorized": False,
        "deployment_ready": False
    }

    (out / "REPORT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print(json.dumps(report, indent=2))
    print(report["status"])

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
