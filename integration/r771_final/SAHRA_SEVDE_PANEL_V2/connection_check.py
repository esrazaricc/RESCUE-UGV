#!/usr/bin/env python3

import json
import math
import time
import rclpy

from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_check_compatible
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


CHAIN = {
    "/cmd_vel_nav": (
        {"controller_server", "behavior_server"},
        {"velocity_smoother"},
    ),
    "/cmd_vel_smoothed": (
        {"velocity_smoother"},
        {"collision_monitor"},
    ),
    "/cmd_vel": (
        {"collision_monitor"},
        {"rescue_nav2_watchdog_bridge"},
    ),
    "/rescue_ugv/cmd_vel_request": (
        {"rescue_nav2_watchdog_bridge"},
        {"rescue_safety_watchdog_v2"},
    ),
    "/model/rescue_ugv/cmd_vel": (
        {"rescue_safety_watchdog_v2"},
        set(),
    ),
}

SENSORS = {
    "/clock": "rosgraph_msgs/msg/Clock",
    "/rescue_ugv/scan": "sensor_msgs/msg/LaserScan",
    "/model/rescue_ugv/odometry": "nav_msgs/msg/Odometry",
}


def endpoint(e):
    q = e.qos_profile
    return {
        "node": e.node_name,
        "namespace": e.node_namespace,
        "type": e.topic_type,
        "reliability": q.reliability.name,
        "durability": q.durability.name,
        "history": q.history.name,
        "depth": q.depth,
    }


def inspect_topic(node, topic):
    pubs = node.get_publishers_info_by_topic(topic)
    subs = node.get_subscriptions_info_by_topic(topic)

    pairs = []

    for p in pubs:
        for s in subs:
            if p.topic_type != s.topic_type:
                status = "TYPE_MISMATCH"
                reason = "Different message types"
            else:
                result = qos_check_compatible(
                    p.qos_profile,
                    s.qos_profile
                )
                compatibility, reason = result
                status = compatibility.name

            pairs.append({
                "publisher": p.node_name,
                "subscriber": s.node_name,
                "status": status,
                "reason": reason,
            })

    return {
        "publishers": [endpoint(p) for p in pubs],
        "subscribers": [endpoint(s) for s in subs],
        "compatibility": pairs,
    }


def main():
    rclpy.init()

    node = Node(
        "sevde_readonly_connection_check",
        parameter_overrides=[
            Parameter("use_sim_time", value=True)
        ],
    )

    buffer = Buffer()
    listener = TransformListener(buffer, node)

    report = {
        "topics": {},
        "tf": {},
        "issues": [],
        "warnings": [],
        "motion_command_sent": False,
        "navigation_goal_sent": False,
        "velocity_subscriptions_created": False,
    }

    try:
        deadline = time.monotonic() + 8

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

        for topic in list(CHAIN) + list(SENSORS):
            row = inspect_topic(node, topic)
            report["topics"][topic] = row

            pubs = row["publishers"]
            subs = row["subscribers"]

            print("\nTOPIC:", topic)
            print("PUBLISHERS:", pubs)
            print("SUBSCRIBERS:", subs)

            if topic in CHAIN:
                expected_pubs, expected_subs = CHAIN[topic]

                actual_pubs = {p["node"] for p in pubs}
                actual_subs = {s["node"] for s in subs}

                if (
                    actual_pubs != expected_pubs
                    or (
                        topic != "/cmd_vel_nav"
                        and len(pubs) != len(expected_pubs)
                    )
                ):
                    report["issues"].append(
                        topic + ": UNEXPECTED_PUBLISHERS"
                    )

                if not expected_subs.issubset(actual_subs):
                    report["issues"].append(
                        topic + ": MISSING_SUBSCRIBERS"
                    )

                if not subs:
                    report["issues"].append(
                        topic + ": NO_SUBSCRIBER"
                    )

                for e in pubs + subs:
                    if e["type"] != "geometry_msgs/msg/Twist":
                        report["issues"].append(
                            topic + ": EXPECTED_TWIST"
                        )

                if topic == "/rescue_ugv/cmd_vel_request":
                    if len(subs) != 1:
                        report["issues"].append(
                            topic + ": SUBSCRIBER_COUNT"
                        )

            else:
                if len(pubs) != 1:
                    report["issues"].append(
                        topic + ": PUBLISHER_COUNT"
                    )

                for e in pubs:
                    if e["type"] != SENSORS[topic]:
                        report["issues"].append(
                            topic + ": SENSOR_TYPE_MISMATCH"
                        )

            for pair in row["compatibility"]:
                print("COMPATIBILITY:", pair)

                if pair["status"] in (
                    "ERROR", "TYPE_MISMATCH"
                ):
                    report["issues"].append({
                        "topic": topic,
                        **pair
                    })

                elif pair["status"] == "WARNING":
                    report["warnings"].append({
                        "topic": topic,
                        **pair
                    })

        frames = [
            ("map", "rescue_ugv/odom"),
            ("rescue_ugv/odom", "rescue_ugv/chassis"),
            ("rescue_ugv/chassis", "rescue_ugv/chassis/lidar"),
            ("map", "rescue_ugv/chassis"),
            ("world", "aerial_recon/sensor_link"),
        ]

        for target, source in frames:
            key = target + " <- " + source

            try:
                tf = buffer.lookup_transform(
                    target, source, Time()
                )

                p = tf.transform.translation
                q = tf.transform.rotation

                values = [
                    p.x, p.y, p.z,
                    q.x, q.y, q.z, q.w
                ]

                valid = (
                    all(math.isfinite(v) for v in values)
                    and abs(
                        q.x*q.x + q.y*q.y
                        + q.z*q.z + q.w*q.w - 1
                    ) < 0.01
                )

                report["tf"][key] = {
                    "valid": valid,
                    "translation": values[:3],
                    "quaternion": values[3:],
                }

                if not valid:
                    report["issues"].append(
                        key + ": INVALID_TRANSFORM"
                    )

            except Exception as exc:
                report["tf"][key] = {
                    "valid": False,
                    "error": str(exc),
                }
                report["issues"].append(
                    key + ": TF_UNAVAILABLE"
                )

            print("TF:", key, report["tf"][key])

        report["status"] = (
            "FAIL" if report["issues"]
            else "REVIEW" if report["warnings"]
            else "PASS"
        )

        print("\n=== CONNECTION_REPORT_JSON ===")
        print(json.dumps(report, indent=2))
        print("=== END_CONNECTION_REPORT_JSON ===")
        print("CONNECTION_CHECK:", report["status"])
        print("MOTION_COMMAND_SENT: NO")
        print("NAVIGATION_GOAL_SENT: NO")

        return 1 if report["issues"] else 0

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
