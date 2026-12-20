import json
import math
import os
import time
from collections import deque
from pathlib import Path

from std_msgs.msg import String
from nav_msgs.msg import Path
from rclpy.qos import qos_profile_sensor_data

TOPICS = {
    "model": "/rescue/r46/model",
    "victims": "/rescue/vla/victims",
    "reports": "/rescue/vla/reports",
    "ack": "/rescue/vla/decision_ack",
    "mission": "/rescue/vla/mission_status",
    "aerial": "/rescue/vla/aerial_status",
    "events": "/rescue/vla/events",
}

def number(v):
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
    )

class VLALive:
    def __init__(self, node):
        self.node = node
        self.messages = {}
        self.errors = {}
        self.history = deque(maxlen=300)
        self.visited = set()
        self.track = deque(maxlen=3000)
        self.pose = None
        self.route = None
        self.subscriptions = []
        self.session = None
        self.last_clock = None

        for key, default in TOPICS.items():
            topic = os.getenv(
                "RESCUE_VLA_" + key.upper() + "_TOPIC",
                default
            )
            sub = node.create_subscription(
                String, topic,
                lambda msg, k=key: self.receive(k, msg),
                qos_profile_sensor_data
            )
            self.subscriptions.append(sub)

        self.subscriptions.append(
            node.create_subscription(
                Path,
                os.getenv("RESCUE_PLAN_TOPIC", "/plan"),
                self.receive_path,
                qos_profile_sensor_data
            )
        )

    def reset(self):
        self.messages.clear()
        self.errors.clear()
        self.history.clear()
        self.visited.clear()
        self.track.clear()
        self.pose = None
        self.route = None

    def check_clock(self):
        clock = self.node.clock_ns
        if clock is not None:
            if (
                self.last_clock is not None
                and clock < self.last_clock
            ):
                self.reset()
            self.last_clock = clock

    def receive(self, key, msg):
        self.check_clock()
        try:
            if len(msg.data) > 2_000_000:
                raise ValueError("MESSAGE_TOO_LARGE")

            def reject_constant(value):
                raise ValueError("NON_FINITE_JSON")

            data = json.loads(
                msg.data, parse_constant=reject_constant
            )

            if not isinstance(data, dict):
                raise ValueError("EXPECTED_OBJECT")

            # Also rejects overflowing numeric values.
            json.dumps(data, allow_nan=False)

            session = data.get("session_id")
            if session is not None:
                if (
                    self.session is not None
                    and session != self.session
                ):
                    self.reset()
                self.session = session

            now = time.monotonic()
            wall = time.time()

            self.messages[key] = {
                "data": data,
                "received": now,
                "wall": wall
            }
            self.errors.pop(key, None)

            if (
                key == "events"
                and data.get("event") == "ARRIVED"
                and self.session is not None
                and data.get("session_id") == self.session
                and isinstance(data.get("target_id"), str)
                and data["target_id"]
            ):
                self.visited.add(data["target_id"])

            if key in ("model", "ack", "events", "reports"):
                self.history.append({
                    "source": key,
                    "received_at": wall,
                    "data": data
                })

        except (ValueError, TypeError, RecursionError) as exc:
            self.messages.pop(key, None)
            self.errors[key] = str(exc)

    def receive_odom(self, msg):
        self.check_clock()
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        if not all(number(v) for v in (
            p.x, p.y, p.z, q.x, q.y, q.z, q.w
        )):
            return

        frame = msg.header.frame_id
        yaw = math.atan2(
            2*(q.w*q.z + q.x*q.y),
            1-2*(q.y*q.y + q.z*q.z)
        )

        if self.pose and self.pose["frame"] != frame:
            self.track.clear()

        self.pose = {
            "x": p.x,
            "y": p.y,
            "z": p.z,
            "yaw_rad": yaw,
            "frame": frame,
            "received": time.monotonic()
        }

        if not self.track or math.dist(
            self.track[-1], (p.x, p.y)
        ) >= 0.05:
            self.track.append((p.x, p.y))

    def receive_path(self, msg):
        self.check_clock()
        points = [
            [p.pose.position.x, p.pose.position.y]
            for p in msg.poses
        ]

        if not all(
            number(v) for p in points for v in p
        ):
            return

        step = max(1, math.ceil(len(points)/2000))

        self.route = {
            "frame": msg.header.frame_id,
            "points": points[::step],
            "received": time.monotonic()
        }


    def read_command_log(self):
        filename = os.getenv("RESCUE_VLA_COMMAND_LOG")
        if not filename:
            return {"status": "NOT_CONFIGURED"}

        try:
            with Path(filename).open("rb") as f:
                f.seek(0, 2)
                size = f.tell()
                offset = max(0, size - 262144)
                f.seek(offset)
                if offset:
                    f.readline()
                raw = f.read(262144)

            # Ignore incomplete records.
            lines = raw.splitlines()
            if raw and not raw.endswith(b"\\n"):
                lines = lines[:-1]

            for line in reversed(lines):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    if row.get("kind") not in ("command", "STOP"):
                        continue
                    data = row.get("data") or {}
                    if row["kind"] == "STOP":
                        data = data.get("decision") or {}
                    if data.get("schema") != "rescue_vla_decision_v1":
                        continue
                    wall = row.get("wall")
                    if not number(wall):
                        continue
                    age = time.time() - wall
                    return {
                        "status": "LOG_RECORD",
                        "decision": data.get("decision"),
                        "decision_id": data.get("decision_id"),
                        "target_id": data.get("target_id"),
                        "age_s": age,
                        "session_verified": False
                    }
                except (ValueError, TypeError, AttributeError):
                    continue

            return {"status": "WAITING"}

        except OSError:
            return {"status": "UNAVAILABLE"}

    def snapshot(self):
        self.check_clock()
        now = time.monotonic()

        streams = {}

        for key in TOPICS:
            row = self.messages.get(key)
            age = now-row["received"] if row else None
            limit = 3.0 if key == "model" else 5.0

            streams[key] = {
                "status": (
                    "INVALID" if key in self.errors
                    else "WAITING" if row is None
                    else "LIVE" if age <= limit
                    else "STALE"
                ),
                "age_s": age,
                "data": row["data"] if row else None,
                "error": self.errors.get(key)
            }

        pose = dict(self.pose) if self.pose else None
        route = dict(self.route) if self.route else None

        if pose:
            pose["age_s"] = now-pose.pop("received")
            pose["fresh"] = pose["age_s"] <= 2

        if route:
            route["age_s"] = now-route.pop("received")
            route["fresh"] = route["age_s"] <= 5

        return {
            "streams": streams,
            "command_log": self.read_command_log(),
            "robot_pose": pose,
            "planned_path": route,
            "travelled_path": list(self.track),
            "history": list(self.history)[-100:],
            "session_id": self.session,
            "visited_targets": sorted(self.visited),
            "read_only": True,
            "source": "ROS2_SUBSCRIPTIONS",
            "freshness_basis": "LOCAL_RECEIPT_TIME"
        }
