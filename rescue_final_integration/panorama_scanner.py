import math
import time
import json
import threading

from collections import deque
from datetime import datetime, timezone

from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from nav2_msgs.action import Spin
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from scripts.safety_watchdog_v2 import (
    analyze_scan, HALF_X, HALF_Y
)


def angle(v):
    return math.atan2(math.sin(v), math.cos(v))


def wait_future(future, seconds):
    end = time.monotonic() + seconds
    while not future.done() and time.monotonic() < end:
        time.sleep(0.05)
    return future.done()


def scan_and_observe(node, observer, planner, deadline):

    lock = threading.Lock()
    scans = deque(maxlen=5)
    detections = deque(maxlen=100)

    report = {
        "version": "PANORAMA_V1",
        "status": "PARTIAL",
        "views": []
    }

    def on_scan(msg):

        stamp = (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec
        )

        with lock:

            if scans and stamp <= scans[-1][0]:
                return

            scans.append(
                (stamp, time.monotonic(), msg)
            )

    def on_detection(msg):

        try:
            p = json.loads(msg.data)
            dt = datetime.fromisoformat(
                p["timestamp"]
            )
            age = (
                datetime.now(timezone.utc)-dt
            ).total_seconds()

            if not -0.2 <= age <= 2:
                return

            stamp = float(p["camera_stamp_sim_s"])

            if not math.isfinite(stamp):
                return

            with lock:
                detections.append(
                    (time.monotonic(), stamp, p)
                )

        except (KeyError,ValueError,TypeError):
            return

    scan_sub = node.create_subscription(
        LaserScan,
        "/rescue_ugv/scan",
        on_scan,
        qos_profile_sensor_data
    )

    det_sub = node.create_subscription(
        String,
        "/rescue_ugv/victim_detection",
        on_detection,
        qos_profile_sensor_data
    )

    client = ActionClient(node, Spin, "/spin")

    def graph_ok():
        return (
            node.ready()
            and node.graph_ok()
            and any(
                p.node_name == "behavior_server"
                for p in node.get_publishers_info_by_topic(
                    "/cmd_vel_nav"
                )
            )
        )

    def rotation_safe():

        with lock:
            recent = list(scans)[-3:]

        if len(recent) < 3:
            print('PANORAMA_RED: LIDAR_KARE_SAYISI',len(recent),flush=True)
            return False

        radius = max(
            0.85,
            math.hypot(HALF_X, HALF_Y)+0.05
        )

        for stamp,received,msg in recent:

            if time.monotonic()-received > 1.2:
                print('PANORAMA_RED: LIDAR_ESKI',round(time.monotonic()-received,3),flush=True)
                return False

            if msg.header.frame_id != "rescue_ugv/chassis/lidar":
                return False

            _,nearest,status = analyze_scan(msg)

            if status != "OK" or nearest < radius:
                print(
                    'PANORAMA_RED:',
                    '| lidar:',status,
                    '| en_yakin_engel:',nearest,
                    '| gerekli_aciklik:',radius,
                    flush=True
                )
                return False

        return True

    def stopped():

        end = min(deadline,time.monotonic()+7)

        while time.monotonic() < end:

            if not graph_ok():
                return False

            if observer.stationary():
                return True

            time.sleep(0.1)

        return False

    def observe():

        if not stopped():
            return None

        current = tuple(node.pose())
        after = time.monotonic()
        end = min(deadline,after+10)

        frames = {}

        while time.monotonic() < end:

            if not graph_ok() or not observer.stationary():
                return None

            with lock:
                recent = list(detections)

            for received,stamp,p in recent:

                if received <= after:
                    continue

                thermal = p.get("thermal_fusion",{})

                if thermal.get("status") != "THERMAL_SYNC_OK":
                    continue

                ts = thermal.get("stamp_sim_s")

                if ts is None:
                    continue

                frames[float(ts)] = p

            if len(frames) >= 5:

                now_pose = node.pose()

                if (
                    math.hypot(
                        now_pose[0]-current[0],
                        now_pose[1]-current[1]
                    ) > 0.05
                    or abs(angle(now_pose[2]-current[2]))
                    > math.radians(3)
                ):
                    return None

                data,_ = node.snapshot()

                planner.camera_observe(
                    data["map"],now_pose
                )

                candidates = []

                for p in frames.values():
                    candidates.extend(
                        p["thermal_fusion"].get(
                            "candidates",[]
                        )
                    )

                view = {
                    "yaw_deg": round(
                        math.degrees(now_pose[2]),2
                    ),
                    "pose": list(now_pose),
                    "frames": len(frames),
                    "thermal_candidates": len(candidates),
                    "confirmed": any(
                        p.get("detected")
                        for p in frames.values()
                    ),
                    "thermal_candidate": any(
                        c.get("streak",0) >= 3
                        for c in candidates
                    )
                }

                return view

            time.sleep(0.1)

        return None

    pending = None
    handle = None
    result = None

    try:

        if observer is None or not client.wait_for_server(
            timeout_sec=3.0
        ):
            report["status"] = "SKIPPED"
            return report

        if not stopped():
            report["status"] = "FATAL"
            return report

        initial = tuple(node.pose())

        for index in range(8):

            if time.monotonic() >= deadline:
                break

            if index > 0:

                if not graph_ok():
                    report["status"] = "FATAL"
                    break

                if (
                    not observer.stationary()
                    or not rotation_safe()
                ):
                    print(
                        "PANORAMA: DONUS_ALANI_UYGUN_DEGIL",
                        flush=True
                    )
                    break

                pose = node.pose()

                target = initial[2] + index*math.pi/4
                delta = angle(target-pose[2])

                if abs(delta) > math.radians(65):
                    break

                goal = Spin.Goal()
                goal.target_yaw = float(delta)
                goal.time_allowance.sec = 25

                if hasattr(goal,"disable_collision_checks"):
                    goal.disable_collision_checks = False

                pending = client.send_goal_async(goal)

                if not wait_future(pending,5):

                    def late_cancel(f):
                        try:
                            h = f.result()
                            if h is not None and h.accepted:
                                h.cancel_goal_async()
                        except Exception:
                            pass

                    pending.add_done_callback(late_cancel)
                    report["status"] = "FATAL"
                    break

                handle = pending.result()

                if handle is None or not handle.accepted:
                    break

                result = handle.get_result_async()

                end = min(
                    deadline,
                    time.monotonic()+60
                )

                fault = False

                while not result.done():

                    if (
                        time.monotonic() >= end
                        or not graph_ok()
                        or not rotation_safe()
                    ):
                        fault = True
                        break

                    current = node.pose()

                    if math.hypot(
                        current[0]-initial[0],
                        current[1]-initial[1]
                    ) > 0.12:
                        fault = True
                        break

                    time.sleep(0.1)

                if fault:

                    cancel = handle.cancel_goal_async()

                    wait_future(cancel,5)
                    wait_future(result,5)

                    report["status"] = "FATAL"
                    break

                if result.result().status != 4:

                    report["status"] = (
                        "PARTIAL" if stopped()
                        else "FATAL"
                    )
                    break

                if not stopped():
                    report["status"] = "FATAL"
                    break

                if abs(angle(node.pose()[2]-target)) > math.radians(10):
                    break

                handle = None
                result = None

            view = observe()

            if view is None:

                report["status"] = (
                    "PARTIAL" if stopped()
                    else "FATAL"
                )
                break

            report["views"].append(view)

            print(
                "PANORAMA_VIEW:",
                index+1,"/8",
                json.dumps(view),
                flush=True
            )

            if view["confirmed"]:
                report["status"] = "CONFIRMED"
                break

            if view["thermal_candidate"]:
                report["status"] = "CANDIDATE"
                break

        if len(report["views"]) == 8:

            headings = sorted(
                v["yaw_deg"] % 360
                for v in report["views"]
            )

            gaps = [
                b-a for a,b in zip(
                    headings,
                    headings[1:]+[headings[0]+360]
                )
            ]

            report["largest_heading_gap_deg"] = max(gaps)

            if (
                report["status"] == "PARTIAL"
                and max(gaps) <= math.degrees(planner.camera_fov)
            ):
                report["status"] = "COMPLETE"

        return report

    finally:

        if handle is not None and handle.accepted:
            if result is None or not result.done():
                wait_future(handle.cancel_goal_async(),5)

                if result is not None:
                    wait_future(result,5)

        node.destroy_subscription(scan_sub)
        node.destroy_subscription(det_sub)

        if (
            (pending is None or pending.done())
            and (result is None or result.done())
        ):
            client.destroy()

        print(
            "PANORAMA_RESULT:",
            json.dumps(report),
            flush=True
        )

# PANORAMA_DIAGNOSTICS_V10
