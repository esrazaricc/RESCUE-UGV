import json
import time
import math
import threading

from collections import deque
from datetime import datetime, timezone

from std_msgs.msg import String
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


class ActiveObserver:

    def __init__(self, node):
        self.node = node
        self.lock = threading.Lock()
        self.frames = deque(maxlen=128)
        self.last_stamp = -1.0
        self.last_odom_stamp = -1.0
        self.last_odom = 0.0
        self.still_since = None
        self.inspected = set()
        self.last_inspection = -100.0
        self.inspections = 0

        self.det_sub = node.create_subscription(
            String,
            "/rescue_ugv/victim_detection",
            self.on_detection,
            qos_profile_sensor_data
        )

        self.odom_sub = node.create_subscription(
            Odometry,
            "/model/rescue_ugv/odometry",
            self.on_odom,
            qos_profile_sensor_data
        )

    def on_detection(self, msg):
        try:
            p = json.loads(msg.data)
            stamp = float(p["camera_stamp_sim_s"])
            age = float(p["image_age_wall_s"])

            t = datetime.fromisoformat(
                p["timestamp"].replace("Z", "+00:00")
            )

            wall_age = (
                datetime.now(timezone.utc)-t
            ).total_seconds()

            if not (
                math.isfinite(stamp)
                and stamp > 0
                and 0 <= age <= 2.0
                and -0.2 <= wall_age <= 3.0
            ):
                return

            thermal = p.get('thermal_fusion', {})

            if not p.get('detected',False):
                candidates = [
                    c for c in thermal.get('candidates',[])
                    if c.get('streak',0)>=2
                    and 300.0 <= c.get('median_kelvin',0) <= 318.0
                ]

                if candidates:
                    c = max(
                        candidates,
                        key=lambda q:q['area_px']
                    )

                    p = dict(p)
                    p['fusion'] = {
                        'source':'THERMAL',
                        'track_id':c['track_id'],
                        'bbox':c['bbox'],
                        'streak':c['streak'],
                        'confirmed':False,
                        'confidence':c.get('rgb_confidence') or 0.0,
                        'color_iou':0.0,
                        'depth_evidence':c
                    }

            with self.lock:
                if stamp <= self.last_stamp:
                    return

                self.last_stamp = stamp
                self.frames.append(
                    (stamp, time.monotonic(), p)
                )

        except Exception:
            return

    def on_odom(self, msg):
        now = time.monotonic()

        stamp = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec/1e9
        )

        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z

        with self.lock:
            if stamp <= self.last_odom_stamp:
                return

            self.last_odom_stamp = stamp

            if now-self.last_odom > 0.6:
                self.still_since = None

            self.last_odom = now

            if (
                math.isfinite(v)
                and math.isfinite(w)
                and abs(v) < 0.025
                and abs(w) < 0.04
            ):
                if self.still_since is None:
                    self.still_since = now
            else:
                self.still_since = None

    def stationary(self):
        now = time.monotonic()

        with self.lock:
            return (
                now-self.last_odom < 0.6
                and self.still_since is not None
                and now-self.still_since >= 1.2
            )

    def candidate_ok(self, p):
        f = p.get("fusion", {})

        if f.get('source') == 'THERMAL':
            return (
                not p.get('detected',False)
                and f.get('track_id') is not None
                and f.get('bbox') is not None
                and f.get('streak',0)>=2
            )


        conf = float(f.get("confidence", 0))
        color = float(f.get("color_iou", 0))

        return (
            not p.get("detected", False)
            and not f.get("confirmed", False)
            and f.get("track_id") is not None
            and f.get("bbox") is not None
            and f.get("streak", 0) >= 2
            and conf >= 0.20
            and (conf >= 0.40 or color >= 0.05)
        )

    def take_candidate(self, allow_thermal=True):
        now = time.monotonic()

        if (
            self.inspections >= 3
            or now-self.last_inspection < 15
        ):
            return None

        with self.lock:
            recent = list(self.frames)[-2:]

        # THERMAL_ACTIVE_OBSERVE_V11
        if recent and __import__('os').getenv('RESCUE_THERMAL_V11') == '1':

            _, received, payload = recent[-1]
            f = payload.get("fusion", {})
            tid = f.get("track_id")

            if (
                now-received <= 1.5
                and allow_thermal
                and f.get("source") == "THERMAL"
                and payload.get("thermal_fusion", {}).get("status") == "THERMAL_SYNC_OK"
                and f.get("streak",0) >= 3
                and f.get("depth_evidence",{}).get("area_px",0) >= 20
                and tid not in self.inspected
                and self.candidate_ok(payload)
            ):
                self.inspected.add(tid)
                self.inspections += 1
                self.last_inspection = now

                print("V11_THERMAL_INSPECTION:",tid,flush=True)

                return payload

        if len(recent) != 2:
            return None

        if __import__('os').getenv('RESCUE_AERIAL_GUIDE') and any(r[2].get('fusion',{}).get('source') != 'THERMAL' for r in recent):
            return None

        if any(now-r[1] > 1.5 for r in recent):
            return None

        first, last = [r[2] for r in recent]
        if not allow_thermal and any(p.get('fusion', {}).get('source') == 'THERMAL' for p in (first, last)):
            return None

        if not (
            self.candidate_ok(first)
            and self.candidate_ok(last)
        ):
            return None

        a = first["fusion"]["track_id"]
        b = last["fusion"]["track_id"]

        if a != b or b in self.inspected:
            return None

        self.inspected.add(b)
        self.inspections += 1
        self.last_inspection = now

        return last

    def observe(self, candidate, mission_deadline):
        tid = candidate["fusion"]["track_id"]

        result = {
            "track_id": tid,
            "initial_candidate": candidate,
            "frames": [],
            "confirmed": False,
            "stop_verified": False,
            "status": "BELIRSIZ"
        }

        deadline = min(
            time.monotonic()+12,
            mission_deadline
        )

        while time.monotonic() < deadline:
            if not self.node.ready() or not self.node.graph_ok():
                result["status"] = "SENSOR_GUVENLIK_KAYBI"
                return result

            if self.stationary():
                break

            time.sleep(0.15)

        if not self.stationary():
            result["status"] = "DURUS_DOGRULANAMADI"
            return result

        result["stop_verified"] = True

        with self.lock:
            after = self.last_stamp

        print(
            "ACTIVE_OBSERVE: DURUS_DOGRULANDI",
            "| track_id:", tid,
            flush=True
        )

        deadline = min(
            time.monotonic()+10,
            mission_deadline
        )

        while time.monotonic() < deadline:

            if (
                not self.node.ready()
                or not self.node.graph_ok()
                or not self.stationary()
            ):
                result["status"] = "GOZLEM_GUVENLIK_KAYBI"
                return result

            with self.lock:
                new_frames = [
                    r for r in self.frames
                    if r[0] > after
                ]

            for stamp, received, p in new_frames:
                after = stamp

                if time.monotonic()-received > 1.5:
                    continue

                f = p.get("fusion", {})

                result["frames"].append({
                    "stamp": stamp,
                    "track_id": f.get("track_id"),
                    "confidence": f.get("confidence", 0),
                    "confirmed": p.get("detected", False),
                    "bbox": f.get("bbox"),
                    "depth": f.get("depth_evidence")
                })

                if p.get("detected", False):
                    result["confirmed"] = True
                    result["status"] = "ONAYLI_ADAY"
                    return result

                if len(result["frames"]) >= 8:
                    result["status"] = "BELIRSIZ_KESFE_DON"
                    return result

            time.sleep(0.15)

        result["status"] = "YETERSIZ_KARE_GUVENLI_DUR"
        return result

# THERMAL_OBSERVER_V1
