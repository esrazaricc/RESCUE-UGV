import json
import math
import time
import threading

from datetime import datetime, timezone
from std_msgs.msg import String


class ThermalPriority:

    def __init__(self, node):
        self.lock = threading.Lock()
        self.current = None
        self.last_stamp = -1.0
        self.hits = 0
        self.used = set()

        self.sub = node.create_subscription(
            String,
            "/rescue_ugv/victim_detection",
            self.callback,
            10
        )

        print("THERMAL_PRIORITY_V1: AKTIF", flush=True)

    def callback(self, msg):
        try:
            p = json.loads(msg.data)

            age = (
                datetime.now(timezone.utc)
                - datetime.fromisoformat(p["timestamp"])
            ).total_seconds()

            if not -0.2 <= age <= 2.0:
                return

            thermal = p.get("thermal_fusion", {})

            with self.lock:

                if (
                    thermal.get("status") != "THERMAL_SYNC_OK"
                    or p.get("detected")
                ):
                    self.current = None
                    self.hits = 0
                    return

                stamp = float(thermal["stamp_sim_s"])

                if not math.isfinite(stamp):
                    return

                if stamp < self.last_stamp:
                    self.current = None
                    self.hits = 0
                    self.last_stamp = -1.0

                if stamp <= self.last_stamp:
                    return

                self.last_stamp = stamp

                candidates = [
                    c for c in thermal.get("candidates", [])
                    if c.get("streak", 0) >= 3
                    and c.get("area_px", 0) >= 20
                ]

                if not candidates:
                    self.current = None
                    self.hits = 0
                    return

                c = max(
                    candidates,
                    key=lambda x: x["area_px"]
                )

                u = float(c["center"][0])

                if not math.isfinite(u) or not 0 <= u < 320:
                    return

                bearing = math.atan2(
                    159.5-u, 190.680575
                )

                tid = c["track_id"]

                if (
                    self.current is not None
                    and self.current["track_id"] == tid
                    and time.monotonic()
                    - self.current["received"] <= 2
                ):
                    self.hits += 1
                else:
                    self.hits = 1

                self.current = {
                    "track_id": tid,
                    "received": time.monotonic(),
                    "bearing": bearing,
                    "area_px": c["area_px"],
                    "temperature_c": c["median_celsius"],
                    "surface_depth_m": c.get("surface_depth_m"),
                    "depth_spread_m": c.get("depth_spread_m")
                }

        except (ValueError, TypeError, KeyError, IndexError):
            return

    def latest(self):
        with self.lock:
            if (
                self.current is None
                or self.hits < 2
                or time.monotonic()
                - self.current["received"] > 1.5
            ):
                return None

            return dict(self.current)

    def prioritize(self, alternatives, pose, candidate):

        heading = pose[2] + candidate["bearing"]
        ux = math.cos(heading)
        uy = math.sin(heading)

        ranked = []

        for g in alternatives:
            dx = g["x"] - pose[0]
            dy = g["y"] - pose[1]

            distance = math.hypot(dx, dy)

            if not 0.8 <= distance <= 1.5:
                continue

            forward = dx*ux + dy*uy
            lateral = abs(-dx*uy + dy*ux)

            # Derinlik belirsizken hedefe dogrudan ilerleme.
            # Yandan alternatif gorus noktasi sec.
            if forward > 0.2 or lateral < 0.5:
                continue

            goal = dict(g)

            goal["yaw"] = math.atan2(uy, ux)
            goal["thermal_viewpoint"] = True
            goal["thermal_track_id"] = candidate["track_id"]
            goal["strict_known_route"] = True
            goal["max_route_length_m"] = 3.0

            goal["unknown_gain"] = goal.get("unknown_gain", 0.0)
            goal["visual_gain"] = goal.get("visual_gain", 0.0)

            score = abs(distance-1.0) + abs(forward)*0.5

            ranked.append((score, goal))

        ranked.sort(key=lambda item: item[0])

        return [g for _, g in ranked]
