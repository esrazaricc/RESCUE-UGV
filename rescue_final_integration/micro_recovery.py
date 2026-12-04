import math
import time

from rclpy.action import ActionClient
from nav2_msgs.action import Spin
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data

from scripts.safety_watchdog_v2 import (
    analyze_scan,
    scan_points,
    trajectory_safe,
    HALF_X,
    HALF_Y
)

def micro_recovery(node, observer):
    if observer is None:
        return False

    frames = []

    def callback(msg):
        stamp = (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec
        )

        if not frames or stamp > frames[-1][0]:
            frames.append(
                (stamp, time.monotonic(), msg)
            )
            del frames[:-5]

    sub = node.create_subscription(
        LaserScan,
        "/rescue_ugv/scan",
        callback,
        qos_profile_sensor_data
    )

    client = ActionClient(node, Spin, "/spin")
    handle = None
    result = None

    def graph_safe():
        publishers = [
            p.node_name
            for p in node.get_publishers_info_by_topic(
                "/cmd_vel_nav"
            )
        ]

        return (
            node.ready()
            and node.graph_ok()
            and "behavior_server" in publishers
        )

    def sweep_safe(points, direction):
        for i in range(31):
            yaw = direction * math.radians(i * 0.5)
            c, s = math.cos(yaw), math.sin(yaw)

            if any(
                abs(c*x+s*y) <= HALF_X
                and abs(-s*x+c*y) <= HALF_Y
                for x,y in points
            ):
                return False

        return True

    def wait_future(future, seconds):
        end = time.monotonic() + seconds

        while not future.done():
            if time.monotonic() >= end:
                return False
            time.sleep(0.05)

        return True

    try:
        deadline = time.monotonic() + 5

        while time.monotonic() < deadline:
            if (
                len(frames) >= 5
                and observer.stationary()
            ):
                break
            time.sleep(0.1)

        if (
            len(frames) < 5
            or not observer.stationary()
            or not graph_safe()
        ):
            print("MICRO_RECOVERY: ONKONTROL_RED")
            return False

        if not client.wait_for_server(timeout_sec=2):
            print("MICRO_RECOVERY: SPIN_YOK")
            return False

        evidence = []

        for stamp, received, scan in list(frames):
            if time.monotonic()-received > 1.5:
                return False

            if scan.header.frame_id != "rescue_ugv/chassis/lidar":
                return False

            if analyze_scan(scan)[2] != "OK":
                return False

            evidence.append(scan_points(scan))

        direction = None

        for sign in (1, -1):
            if all(
                sweep_safe(points, sign)
                and trajectory_safe(
                    points, 0.0, sign*0.125
                )
                for points in evidence
            ):
                direction = sign
                break

        if direction is None:
            print("MICRO_RECOVERY: GUVENLI_DONUS_YOK")
            return False

        if not graph_safe() or not observer.stationary():
            return False

        initial = node.pose()

        goal = Spin.Goal()
        goal.target_yaw = direction*math.radians(10)
        goal.time_allowance.sec = 10

        if hasattr(goal, "disable_collision_checks"):
            goal.disable_collision_checks = False

        print(
            "MICRO_RECOVERY: DONUS",
            direction*10,
            flush=True
        )

        send = client.send_goal_async(goal)

        if not wait_future(send, 5):
            def cancel_late(future):
                try:
                    late = future.result()
                    if late and late.accepted:
                        late.cancel_goal_async()
                except Exception:
                    pass

            send.add_done_callback(cancel_late)
            return False

        handle = send.result()

        if not handle or not handle.accepted:
            return False

        result = handle.get_result_async()
        deadline = time.monotonic()+20

        while not result.done():
            if time.monotonic() >= deadline:
                return False

            if not graph_safe():
                return False

            if not frames:
                return False

            _, received, scan = frames[-1]

            if time.monotonic()-received > 0.6:
                return False

            if (
                analyze_scan(scan)[2] != "OK"
                or not trajectory_safe(
                    scan_points(scan), 0.0, 0.0
                )
            ):
                return False

            pose = node.pose()
            delta = math.atan2(
                math.sin(pose[2]-initial[2]),
                math.cos(pose[2]-initial[2])
            )

            if abs(delta) > math.radians(13):
                return False

            if math.hypot(
                pose[0]-initial[0],
                pose[1]-initial[1]
            ) > 0.05:
                return False

            time.sleep(0.1)

        if result.result().status != 4:
            print("MICRO_RECOVERY: NAV2_SPIN_BASARISIZ")
            return False

        deadline = time.monotonic()+6

        while time.monotonic() < deadline:
            if not graph_safe():
                return False
            if observer.stationary():
                break
            time.sleep(0.1)

        final = node.pose()

        delta = math.degrees(math.atan2(
            math.sin(final[2]-initial[2]),
            math.cos(final[2]-initial[2])
        ))

        success = (
            observer.stationary()
            and 7 <= direction*delta <= 13
        )

        print(
            "MICRO_RECOVERY_RESULT:",
            success,
            "| donus_deg:", round(delta, 2),
            flush=True
        )

        return success

    finally:
        if handle is not None and (
            result is None or not result.done()
        ):
            cancel = handle.cancel_goal_async()
            wait_future(cancel, 5)

            if result is not None:
                wait_future(result, 5)

        node.destroy_subscription(sub)
        client.destroy()
