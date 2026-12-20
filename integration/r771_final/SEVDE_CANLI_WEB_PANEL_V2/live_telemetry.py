#!/usr/bin/env python3

import math
import re
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    qos_profile_sensor_data,
)
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan
from rosgraph_msgs.msg import Clock
from action_msgs.msg import GoalStatusArray
from rcl_interfaces.msg import Log
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener

from connection_check import CHAIN, inspect_topic
from vla_live import VLALive


VELOCITY_TOPICS = {
    "controller": "/cmd_vel_nav",
    "smoother": "/cmd_vel_smoothed",
    "collision_monitor": "/cmd_vel",
    "watchdog": "/model/rescue_ugv/cmd_vel",
}

CAMERAS = {
    "ground_rgb": "/rescue_ugv/camera",
    "ground_thermal": "/rescue_ugv/thermal",
    "ground_depth": "/rescue_ugv/depth",
    "aerial_rgb": "/aerial/rgb",
    "aerial_thermal": "/aerial/thermal",
    "aerial_depth": "/aerial/depth",
}

FRAMES = [
    ("map", "rescue_ugv/odom"),
    ("rescue_ugv/odom", "rescue_ugv/chassis"),
    ("rescue_ugv/chassis", "rescue_ugv/chassis/lidar"),
    ("map", "rescue_ugv/chassis"),
    ("world", "aerial_recon/sensor_link"),
]


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


class LiveTelemetry(Node):

    def __init__(self, gate_log):
        super().__init__(
            "sevde_readonly_live_panel",
            parameter_overrides=[
                Parameter("use_sim_time", value=True)
            ],
        )

        self.gate_log = Path(gate_log)
        self.values = {}
        self.images = {}
        self.graph = {}
        self.transforms = {}
        self.goals = {}
        self.logs = {}
        self.clock_ns = None
        self.bridge = CvBridge()
        self.buffer = Buffer()
        self.listener = TransformListener(
            self.buffer, self
        )

        for name, topic in VELOCITY_TOPICS.items():
            self.create_subscription(
                Twist,
                topic,
                lambda m, n=name: self.velocity(n, m),
                qos_profile_sensor_data,
            )

        self.create_subscription(
            Odometry,
            "/model/rescue_ugv/odometry",
            self.odom,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            LaserScan,
            "/rescue_ugv/scan",
            lambda m: self.sensor("lidar", m),
            qos_profile_sensor_data,
        )

        self.create_subscription(
            Clock,
            "/clock",
            self.clock_callback,
            qos_profile_sensor_data,
        )

        for name, topic in CAMERAS.items():
            self.create_subscription(
                Image,
                topic,
                lambda m, n=name: self.camera(n, m),
                qos_profile_sensor_data,
            )

        action_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        for name in (
            "navigate_to_pose",
            "navigate_through_poses",
            "follow_path",
            "compute_path_to_pose",
        ):
            self.create_subscription(
                GoalStatusArray,
                f"/{name}/_action/status",
                lambda m, n=name: self.goal(n, m),
                action_qos,
            )

        self.create_subscription(
            Log, "/rosout", self.log_callback, 10
        )

        # Gate cikisina abone OLUNMAZ.
        # Guvenlik sisteminin tek abone sarti korunur.

        self.vla_live = VLALive(self)
        self.last_refresh = 0.0

    def clock_callback(self, msg):
        self.clock_ns = (
            msg.clock.sec * 10**9
            + msg.clock.nanosec
        )

    def velocity(self, name, msg):
        self.values[name] = {
            "linear": finite(msg.linear.x),
            "angular": finite(msg.angular.z),
            "received": time.monotonic(),
            "source": "ROS_TOPIC",
        }

    def sensor(self, name, msg):
        stamp = msg.header.stamp
        self.values[name] = {
            "received": time.monotonic(),
            "stamp_ns": (
                stamp.sec * 10**9 + stamp.nanosec
            ),
            "frame": msg.header.frame_id,
        }

    def odom(self, msg):
        self.velocity("odom", msg.twist.twist)
        self.sensor("odometry", msg)
        self.vla_live.receive_odom(msg)

    def camera(self, name, msg):
        self.sensor(name, msg)

        now = time.monotonic()
        previous = self.images.get(name)

        # Kamera basina en fazla 2 FPS web goruntusu.
        if previous and now - previous[0] < 0.5:
            return

        try:
            if name.endswith("_rgb"):
                image = self.bridge.imgmsg_to_cv2(
                    msg, desired_encoding="bgr8"
                )
            else:
                raw = self.bridge.imgmsg_to_cv2(
                    msg, desired_encoding="passthrough"
                )

                raw = np.asarray(raw, dtype=np.float32)
                valid = np.isfinite(raw)

                if name.endswith("_depth"):
                    valid &= raw > 0

                normalized = np.zeros(
                    raw.shape, dtype=np.uint8
                )

                if valid.any():
                    lo = float(raw[valid].min())
                    hi = float(raw[valid].max())

                    if hi > lo:
                        normalized[valid] = np.clip(
                            (raw[valid] - lo)
                            * 255 / (hi - lo),
                            0, 255
                        ).astype(np.uint8)

                image = cv2.applyColorMap(
                    normalized, cv2.COLORMAP_TURBO
                )
                image[~valid] = 0

            height, width = image.shape[:2]

            if width > 480:
                image = cv2.resize(
                    image,
                    (480, max(1, int(height*480/width))),
                    interpolation=cv2.INTER_AREA,
                )

            ok, data = cv2.imencode(
                ".jpg", image,
                [cv2.IMWRITE_JPEG_QUALITY, 75],
            )

            if ok:
                self.images[name] = (
                    now, data.tobytes()
                )

        except Exception as exc:
            self.values[name]["decode_error"] = str(exc)

    def goal(self, name, msg):
        self.goals[name] = {
            "statuses": [
                int(item.status)
                for item in msg.status_list
            ],
            "received": time.monotonic(),
        }

    def log_callback(self, msg):
        name = msg.name.lower()

        if any(k in name for k in (
            "watchdog", "controller",
            "collision_monitor", "bt_navigator",
            "planner", "velocity_smoother"
        )):
            self.logs[msg.name] = {
                "message": msg.msg,
                "level": int(msg.level),
                "received": time.monotonic(),
            }

    def read_gate(self):
        try:
            with self.gate_log.open("rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - 16384))
                text = f.read().decode(
                    "utf-8", errors="replace"
                )

            matches = re.findall(
                r"([^\r\n|]+)\s*\|\s*hiz:\s*"
                r"([-+0-9.eE]+)\s*\|\s*donus:\s*"
                r"([-+0-9.eE]+)",
                text,
            )

            if not matches:
                return None

            reason, linear, angular = matches[-1]

            return {
                "reason": reason.strip(),
                "linear": finite(linear),
                "angular": finite(angular),
                "age_s": max(
                    0, time.time()
                    - self.gate_log.stat().st_mtime
                ),
                "source": "GATE_LOG",
                "sampled": True,
            }

        except (OSError, ValueError):
            return None

    def refresh_connections(self):
        for topic in CHAIN:
            row = inspect_topic(self, topic)

            expected_pubs, expected_subs = CHAIN[topic]
            pubs = row["publishers"]
            subs = row["subscribers"]

            actual_pubs = {p["node"] for p in pubs}
            actual_subs = {s["node"] for s in subs}

            issues = []

            if actual_pubs != expected_pubs:
                issues.append("PUBLISHER_MISMATCH")

            if (
                topic != "/cmd_vel_nav"
                and len(pubs) != len(expected_pubs)
            ):
                issues.append("PUBLISHER_COUNT")

            if not expected_subs.issubset(actual_subs):
                issues.append("MISSING_SUBSCRIBER")

            if not subs:
                issues.append("NO_SUBSCRIBER")

            if (
                topic == "/rescue_ugv/cmd_vel_request"
                and len(subs) != 1
            ):
                issues.append("REQUEST_SUBSCRIBER_COUNT")

            if any(
                e["type"] != "geometry_msgs/msg/Twist"
                for e in pubs + subs
            ):
                issues.append("TYPE_MISMATCH")

            if any(
                p["status"] in ("ERROR", "TYPE_MISMATCH")
                for p in row["compatibility"]
            ):
                issues.append("QOS_OR_TYPE_ERROR")

            warnings = any(
                p["status"] == "WARNING"
                for p in row["compatibility"]
            )

            row["issues"] = issues
            row["status"] = (
                "FAIL" if issues
                else "REVIEW" if warnings
                else "PASS"
            )

            self.graph[topic] = row

        for target, source in FRAMES:
            key = f"{target} <- {source}"

            try:
                tf = self.buffer.lookup_transform(
                    target, source, Time()
                )

                p = tf.transform.translation
                q = tf.transform.rotation

                stamp = (
                    tf.header.stamp.sec * 10**9
                    + tf.header.stamp.nanosec
                )

                valid = (
                    all(math.isfinite(v) for v in (
                        p.x, p.y, p.z,
                        q.x, q.y, q.z, q.w
                    ))
                    and abs(
                        q.x*q.x + q.y*q.y
                        + q.z*q.z + q.w*q.w - 1
                    ) < 0.01
                )

                self.transforms[key] = {
                    "valid": valid,
                    "stamp_ns": stamp,
                    "age_s": (
                        (self.clock_ns-stamp)/1e9
                        if self.clock_ns is not None
                        and stamp > 0
                        else None
                    ),
                    "static_or_zero_stamp": stamp == 0,
                    "future_tolerance_s": (
                        0.5 if key == "map <- rescue_ugv/odom"
                        else 0.1
                    ),
                }

            except Exception as exc:
                self.transforms[key] = {
                    "valid": False,
                    "error": str(exc),
                }

    def snapshot(self):
        now = time.monotonic()

        if now - self.last_refresh >= 1.0:
            self.refresh_connections()
            self.last_refresh = now

        values = {}

        for name, row in self.values.items():
            data = dict(row)
            data["age_s"] = now - data.pop("received")

            threshold = (
                2.0 if name.startswith("aerial_")
                else 1.0
            )

            data["fresh"] = (
                data["age_s"] <= threshold
            )

            stamp = data.get("stamp_ns")

            if stamp and self.clock_ns is not None:
                data["stamp_age_s"] = (
                    self.clock_ns - stamp
                ) / 1e9

            values[name] = data

        values["gate"] = self.read_gate()

        return {
            "time": time.time(),
            "values": values,
            "connections": self.graph,
            "tf": self.transforms,
            "goals": {
                name: {
                    **row,
                    "age_s": now - row["received"],
                }
                for name, row in self.goals.items()
            },
            "logs": {
                name: {
                    **row,
                    "age_s": now - row["received"],
                }
                for name, row in self.logs.items()
            },
            "camera_available": {
                name: (
                    name in self.images
                    and now-self.images[name][0] < 3
                )
                for name in CAMERAS
            },
            "vla_live": self.vla_live.snapshot(),
            "read_only": True,
            "motion_command_sent": False,
            "navigation_goal_sent": False,
        }
