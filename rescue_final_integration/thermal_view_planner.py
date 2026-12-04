import math
import time
import json
import argparse

import cv2
import numpy as np
import rclpy

from std_msgs.msg import String
from rclpy.time import Time
from rclpy.action import ActionClient
from nav2_msgs.action import ComputePathToPose
from nav2_msgs.srv import GetCostmap

from thermal_localizer import (
    ThermalLocalizer,
    camera_geometry
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", required=True)
    args = parser.parse_args()

    geometry = camera_geometry(args.world)

    rclpy.init()
    node = ThermalLocalizer(geometry)

    observations = []

    def callback(msg):
        data = json.loads(msg.data)

        for c in data.get("locations", []):
            if (
                c.get("map_location_available")
                and c.get("depth_quality_ok")
                and c.get("valid_fraction", 0) >= 0.5
            ):
                observations.append((
                    data["stamp_sim_s"],
                    c["map_xyz_m"]
                ))

    sub = node.create_subscription(
        String,
        "/rescue_ugv/thermal_locations",
        callback,
        10
    )

    try:
        deadline = time.monotonic() + 30
        target = None

        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

            unique = dict(observations)
            recent = sorted(unique.items())[-3:]

            if len(recent) < 3:
                continue

            points = np.array([p for _,p in recent])
            center = np.median(points, axis=0)

            if np.max(
                np.linalg.norm(points-center, axis=1)
            ) <= 0.15:
                target = center
                break

        if target is None:
            print("HARITA_KONUMU_DOGRULANAMADI")
            return

        print("KAZAZEDE_MAP_ADAYI:", target.tolist())

        tf = node.tf.lookup_transform(
            "map",
            "rescue_ugv/chassis",
            Time()
        )

        robot = np.array([
            tf.transform.translation.x,
            tf.transform.translation.y
        ])

        target = target[:2]

        client = node.create_client(
            GetCostmap,
            "/global_costmap/get_costmap"
        )

        if not client.wait_for_service(timeout_sec=10):
            print("COSTMAP_HAZIR_DEGIL")
            return

        future = client.call_async(GetCostmap.Request())

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=10
        )

        if not future.done() or future.result() is None:
            print("COSTMAP_ALINAMADI")
            return

        cm = future.result().map

        if cm.header.frame_id != "map":
            raise ValueError("COSTMAP_FRAME_HATASI")

        res = cm.metadata.resolution
        origin = cm.metadata.origin.position
        q = cm.metadata.origin.orientation

        if abs(q.z) > 1e-6 or abs(q.x) > 1e-6 or abs(q.y) > 1e-6:
            raise ValueError("COSTMAP_ROTASYONU")

        grid = np.array(
            cm.data, dtype=np.uint8
        ).reshape(
            cm.metadata.size_y,
            cm.metadata.size_x
        )

        def distance_field(free):
            padded = np.pad(
                free.astype(np.uint8), 1
            )

            return cv2.distanceTransform(
                padded, cv2.DIST_L2,
                cv2.DIST_MASK_PRECISE
            )[1:-1, 1:-1]*res

        obstacle_dist = distance_field(grid < 254)
        known_dist = distance_field(grid != 255)

        def safe(point):
            c = math.floor((point[0]-origin.x)/res)
            r = math.floor((point[1]-origin.y)/res)

            if not (
                0 <= r < grid.shape[0]
                and 0 <= c < grid.shape[1]
            ):
                return False

            margin = math.sqrt(2)*res

            return (
                grid[r,c] < 253
                and obstacle_dist[r,c]-margin >= 0.85
                and known_dist[r,c]-margin >= 0.565
            )

        def path_safe(points):
            for a,b in zip(points[:-1], points[1:]):
                steps = max(
                    1, math.ceil(
                        np.linalg.norm(b-a)/(res/2)
                    )
                )

                for t in np.linspace(0,1,steps+1):
                    if not safe(a+t*(b-a)):
                        return False

            return True

        angle = math.atan2(
            robot[1]-target[1],
            robot[0]-target[0]
        )


        from collections import Counter

        print("COSTMAP_BOYUT:", grid.shape)
        print("COSTMAP_COZUNURLUK:", res)
        print("BILINEN_HUCRE:", int(np.sum(grid != 255)))
        print("BILINMEYEN_HUCRE:", int(np.sum(grid == 255)))
        print("BOS_HUCRE:", int(np.sum(grid == 0)))
        print("ROBOT_MAP:", robot.tolist())

        def inspect(point):
            c = math.floor((point[0]-origin.x)/res)
            r = math.floor((point[1]-origin.y)/res)

            if not (
                0 <= r < grid.shape[0]
                and 0 <= c < grid.shape[1]
            ):
                return {
                    "reason":"HARITA_DISI"
                }

            margin = math.sqrt(2)*res

            cost = int(grid[r,c])
            clearance = float(obstacle_dist[r,c])-margin
            known = float(known_dist[r,c])-margin

            if cost == 255:
                reason = "BILINMEYEN_HUCRE"
            elif cost >= 253:
                reason = "ENGEL_HUCRESI"
            elif known < 0.565:
                reason = "GOVDE_ALANI_BILINMIYOR"
            elif clearance < 0.85:
                reason = "ACIKLIK_YETERSIZ"
            else:
                reason = "UYGUN"

            return {
                "reason":reason,
                "cost":cost,
                "clearance_m":round(clearance,3),
                "known_clearance_m":round(known,3)
            }

        print(
            "ROBOT_BASLANGIC_KONTROLU:",
            json.dumps(inspect(robot))
        )

        candidates = []
        rejected = Counter()

        radii = (2.0,2.25,2.5,2.75,3.0,3.25)

        for radius in radii:
            accepted_count = 0

            for offset in range(0,360,15):

                theta = angle + math.radians(offset)

                point = target + radius*np.array([
                    math.cos(theta),
                    math.sin(theta)
                ])

                info = inspect(point)

                if info["reason"] != "UYGUN":
                    rejected[info["reason"]] += 1
                    continue

                if not safe(point):
                    rejected["GUVENLIK_FILTRESI"] += 1
                    continue

                if np.linalg.norm(point-robot)<0.25:
                    rejected["ROBOTA_COK_YAKIN"] += 1
                    continue

                candidates.append(point)
                accepted_count += 1

            print(
                "YARICAP:",radius,
                "| UYGUN_NOKTA:",accepted_count
            )

        candidates.sort(
            key=lambda p: (
                np.linalg.norm(p-robot)
                + abs(np.linalg.norm(p-target)-2.25)
            )
        )

        print(
            "ADAY_RED_NEDENLERI:",
            json.dumps(dict(rejected))
        )

        print("GUVENLI_ADAY_NOKTA:",len(candidates))

        if not safe(robot):
            print("ROBOT_BASLANGIC_ALANI_DOGRULANAMADI")
            return

        if not candidates:
            print("GUVENLI_GOZLEM_ROTASI_YOK")
            return

        planner = ActionClient(
            node, ComputePathToPose,
            "/compute_path_to_pose"
        )

        if not planner.wait_for_server(timeout_sec=10):
            print("NAV2_PLANNER_YOK")
            return

        accepted = []

        for point in candidates[:8]:
            yaw = math.atan2(
                target[1]-point[1],
                target[0]-point[0]
            )

            goal = ComputePathToPose.Goal()
            goal.goal.header.frame_id = "map"
            goal.goal.header.stamp = (
                node.get_clock().now().to_msg()
            )

            goal.goal.pose.position.x = float(point[0])
            goal.goal.pose.position.y = float(point[1])
            goal.goal.pose.orientation.z = math.sin(yaw/2)
            goal.goal.pose.orientation.w = math.cos(yaw/2)
            goal.use_start = False
            goal.planner_id = "GridBased"

            send = planner.send_goal_async(goal)

            rclpy.spin_until_future_complete(
                node, send, timeout_sec=5
            )

            if not send.done():
                continue

            handle = send.result()

            if handle is None or not handle.accepted:
                continue

            result = handle.get_result_async()

            rclpy.spin_until_future_complete(
                node, result, timeout_sec=10
            )

            if not result.done():
                handle.cancel_goal_async()
                continue

            response = result.result()

            if response is None or response.status != 4:
                continue

            path = response.result.path

            if path.header.frame_id != "map":
                continue

            xy = [
                np.array([
                    p.pose.position.x,
                    p.pose.position.y
                ])
                for p in path.poses
            ]

            if not xy:
                continue

            if np.linalg.norm(xy[-1]-point)>0.15:
                continue

            xy = [robot]+xy+[point]

            if not path_safe(xy):
                continue

            length = sum(
                np.linalg.norm(b-a)
                for a,b in zip(xy[:-1],xy[1:])
            )

            item = {
                "x": float(point[0]),
                "y": float(point[1]),
                "yaw_deg": math.degrees(yaw),
                "candidate_distance_m": round(
                    np.linalg.norm(point-target),3
                ),
                "path_length_m": round(float(length),3)
            }

            accepted.append(item)

            print(
                "GOZLEM_ROTASI_UYGUN:",
                json.dumps(item),
                flush=True
            )

        if accepted:
            best = min(
                accepted,
                key=lambda p:p["path_length_m"]
            )

            print(
                "SECILEN_GOZLEM_NOKTASI:",
                json.dumps(best),
                flush=True
            )
        else:
            print("GUVENLI_GOZLEM_ROTASI_YOK")

    finally:
        print("HAREKET_KOMUTU_GONDERILMEDI")
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

# VIEW_PLANNER_V2
