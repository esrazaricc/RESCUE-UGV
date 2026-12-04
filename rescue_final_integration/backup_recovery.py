import math
import time

from rclpy.action import ActionClient
from nav2_msgs.action import BackUp
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data

from scripts.safety_watchdog_v2 import (
    analyze_scan,
    scan_points,
    trajectory_safe,
    HALF_X,
    HALF_Y
)

def backup_recovery(node, observer):
    if observer is None:
        return False

    scans = []
    odom = [None, 0.0]

    def on_scan(msg):
        stamp = (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec
        )
        if not scans or stamp > scans[-1][0]:
            scans.append(
                (stamp,time.monotonic(),msg)
            )
            del scans[:-5]

    def on_odom(msg):
        odom[:] = [msg,time.monotonic()]

    scan_sub = node.create_subscription(
        LaserScan,
        "/rescue_ugv/scan",
        on_scan,
        qos_profile_sensor_data
    )

    odom_sub = node.create_subscription(
        Odometry,
        "/model/rescue_ugv/odometry",
        on_odom,
        qos_profile_sensor_data
    )

    client = ActionClient(node,BackUp,"/backup")
    handle = None
    result = None

    def safe_graph():
        sources = [
            p.node_name
            for p in node.get_publishers_info_by_topic(
                "/cmd_vel_nav"
            )
        ]
        return (
            node.ready()
            and node.graph_ok()
            and "behavior_server" in sources
        )

    def points_of(scan):
        if scan.header.frame_id != "rescue_ugv/chassis/lidar":
            raise RuntimeError("LIDAR_FRAME_HATASI")

        if analyze_scan(scan)[2] != "OK":
            raise RuntimeError("LIDAR_GECERSIZ")

        return scan_points(scan)

    def sweep_safe(points,distance):
        # Tum geri hareket koridorunu denetle.
        return not any(
            -HALF_X-distance <= x <= HALF_X
            and abs(y) <= HALF_Y
            for x,y in points
        )

    def odom_pose():
        msg,received = odom

        if msg is None or time.monotonic()-received > 0.6:
            raise RuntimeError("ODOMETRI_ESKI")

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        yaw = math.atan2(
            2*(q.w*q.z+q.x*q.y),
            1-2*(q.y*q.y+q.z*q.z)
        )

        if not all(math.isfinite(v) for v in (p.x,p.y,yaw)):
            raise RuntimeError("ODOMETRI_GECERSIZ")

        return p.x,p.y,yaw

    def wait_future(future,seconds):
        end = time.monotonic()+seconds
        while not future.done():
            if time.monotonic() >= end:
                return False
            time.sleep(0.05)
        return True

    try:
        if not client.wait_for_server(timeout_sec=2):
            return False

        deadline = time.monotonic()+5

        while time.monotonic()<deadline:
            if len(scans)>=5 and observer.stationary():
                break
            time.sleep(0.1)

        if (
            len(scans)<5
            or not observer.stationary()
            or not safe_graph()
        ):
            return False

        for _,received,scan in list(scans):
            if time.monotonic()-received > 1.5:
                return False

            points = points_of(scan)

            if not (
                sweep_safe(points,0.35)
                and trajectory_safe(points,-0.06,0.0)
            ):
                print("BACKUP_RECOVERY: ARKA_KORIDOR_UYGUN_DEGIL")
                return False

        initial = odom_pose()

        if not safe_graph() or not observer.stationary():
            return False

        goal = BackUp.Goal()
        goal.target.x = -0.25
        goal.speed = 0.06
        goal.time_allowance.sec = 15

        if hasattr(goal,"disable_collision_checks"):
            goal.disable_collision_checks = False

        print(
            "BACKUP_RECOVERY: ARKA_KORIDOR_UYGUN",
            flush=True
        )

        send = client.send_goal_async(goal)

        if not wait_future(send,5):
            print("BACKUP_RECOVERY: KABUL_ZAMAN_ASIMI")
            return False

        handle = send.result()

        if not handle or not handle.accepted:
            return False

        result = handle.get_result_async()
        deadline = time.monotonic()+30

        def displacement():
            x,y,yaw = odom_pose()
            dx,dy = x-initial[0],y-initial[1]

            backward = -(
                dx*math.cos(initial[2])
                + dy*math.sin(initial[2])
            )

            lateral = abs(
                -dx*math.sin(initial[2])
                + dy*math.cos(initial[2])
            )

            drift = abs(math.atan2(
                math.sin(yaw-initial[2]),
                math.cos(yaw-initial[2])
            ))

            return backward,lateral,drift

        while not result.done():
            if (
                time.monotonic()>=deadline
                or not safe_graph()
            ):
                return False

            _,received,scan = scans[-1]

            if time.monotonic()-received>0.6:
                return False

            if not trajectory_safe(
                points_of(scan),-0.06,0.0
            ):
                print("BACKUP_RECOVERY: ENGEL")
                return False

            distance,lateral,drift = displacement()

            if (
                distance>0.30
                or distance< -0.02
                or lateral>0.04
                or drift>math.radians(5)
            ):
                return False

            time.sleep(0.1)

        response = result.result()

        if response.status != 4:
            print("BACKUP_RECOVERY: NAV2_RED")
            return False

        deadline = time.monotonic()+6

        while time.monotonic()<deadline:
            if not safe_graph():
                return False
            if observer.stationary():
                break
            time.sleep(0.1)

        distance,lateral,drift = displacement()

        success = (
            observer.stationary()
            and safe_graph()
            and 0.20<=distance<=0.30
            and lateral<=0.04
            and drift<=math.radians(5)
        )

        print(
            "BACKUP_RECOVERY_RESULT:",
            success,
            "| mesafe_m:",round(distance,3),
            flush=True
        )

        return success

    except Exception as exc:
        print("BACKUP_RECOVERY_ERROR:",str(exc))
        return False

    finally:
        if handle is not None and (
            result is None or not result.done()
        ):
            cancel = handle.cancel_goal_async()
            wait_future(cancel,5)

            if result is not None:
                wait_future(result,5)

        node.destroy_subscription(scan_sub)
        node.destroy_subscription(odom_sub)
        client.destroy()
