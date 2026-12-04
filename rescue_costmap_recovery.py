import math
import time
from collections import deque

import rclpy
from rclpy.time import Time
from rclpy.action import ActionClient
from tf2_ros import Buffer, TransformListener
from nav2_msgs.srv import GetCostmap
from nav2_msgs.action import ComputePathToPose

rclpy.init()
node = rclpy.create_node("rescue_costmap_recovery")

buffer = Buffer()
listener = TransformListener(buffer, node)

client = node.create_client(
    GetCostmap,
    "/global_costmap/get_costmap"
)

planner = ActionClient(
    node,
    ComputePathToPose,
    "/compute_path_to_pose"
)

def wait(future, timeout):
    rclpy.spin_until_future_complete(
        node, future, timeout_sec=timeout
    )
    if not future.done():
        raise RuntimeError("ROS zaman asimi")
    return future.result()

def main():
    if not client.wait_for_service(timeout_sec=10.0):
        raise RuntimeError("Costmap servisi bulunamadi")

    if not planner.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("Nav2 planlayici bulunamadi")

    deadline = time.monotonic() + 10

    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if buffer.can_transform(
            "map", "rescue_ugv/chassis", Time()
        ):
            break

    tf = buffer.lookup_transform(
        "map", "rescue_ugv/chassis", Time()
    )

    px = tf.transform.translation.x
    py = tf.transform.translation.y

    cm = wait(client.call_async(GetCostmap.Request()), 10).map

    if cm.header.frame_id != "map":
        raise RuntimeError("Costmap frame uyusmazligi")

    w = cm.metadata.size_x
    h = cm.metadata.size_y
    res = cm.metadata.resolution
    ox = cm.metadata.origin.position.x
    oy = cm.metadata.origin.position.y
    grid = cm.data

    def cell(x, y):
        return (
            math.floor((x - ox) / res),
            math.floor((y - oy) / res)
        )

    def cost(c, r):
        if not (0 <= c < w and 0 <= r < h):
            return 255
        return int(grid[r * w + c])

    def world(c, r):
        return (
            ox + (c + 0.5) * res,
            oy + (r + 0.5) * res
        )

    sc, sr = cell(px, py)

    print("ROBOT_MAP_POSE:", px, py)
    print("ROBOT_COST:", cost(sc, sr))
    print("COSTMAP_SIZE:", w, h)
    print("COZUNURLUK:", res)

    for x, y in [(3.787, -0.7), (1.483, 0.13)]:
        c, r = cell(x, y)
        print("ESKI_HEDEF_COST:", x, y, cost(c, r))

    if cost(sc, sr) >= 253:
        print("BASLANGIC_HUCRESI_GECERSIZ")
        return

    queue = deque([(sc, sr)])
    visited = {(sc, sr)}

    while queue:
        c, r = queue.popleft()

        for dc, dr in ((1,0), (-1,0), (0,1), (0,-1)):
            q = (c + dc, r + dr)

            if q in visited or cost(*q) >= 253:
                continue

            visited.add(q)
            queue.append(q)

    print("COSTMAP_ERISILEBILIR_HUCRE:", len(visited))

    for x, y in [(3.787, -0.7), (1.483, 0.13)]:
        print(
            "ESKI_HEDEF_BAGLANTISI:",
            x, y, cell(x, y) in visited
        )

    sectors = {}

    radius = 0.85
    n = math.ceil(radius / res + 1)

    def clearance_ok(c, r):
        for dr in range(-n, n + 1):
            for dc in range(-n, n + 1):
                if math.hypot(dc, dr) * res > radius + res:
                    continue
                if cost(c + dc, r + dr) >= 254:
                    return False
        return True

    for c, r in visited:
        x, y = world(c, r)
        distance = math.hypot(x - px, y - py)

        if not 0.8 <= distance <= 3.0:
            continue

        if not clearance_ok(c, r):
            continue

        yaw = math.atan2(y - py, x - px)
        sector = int((yaw + math.pi) / (math.pi / 4)) % 8

        score = cost(c, r) + 10 * abs(distance - 1.5)

        if sector not in sectors or score < sectors[sector][0]:
            sectors[sector] = (score, x, y, yaw)

    candidates = sorted(sectors.values())

    print("YENI_KURTARMA_ADAYLARI:", len(candidates))

    accepted = 0

    for _, x, y, yaw in candidates:
        goal = ComputePathToPose.Goal()

        goal.goal.header.frame_id = "map"
        goal.goal.pose.position.x = x
        goal.goal.pose.position.y = y
        goal.goal.pose.orientation.z = math.sin(yaw / 2)
        goal.goal.pose.orientation.w = math.cos(yaw / 2)

        goal.planner_id = "GridBased"
        goal.use_start = False

        handle = wait(planner.send_goal_async(goal), 8)

        if not handle.accepted:
            print("ADAY_RED:", x, y)
            continue

        future = handle.get_result_async()

        try:
            response = wait(future, 12)
        except RuntimeError:
            wait(handle.cancel_goal_async(), 3)
            raise

        result = response.result
        points = len(result.path.poses)

        print(
            "ADAY:",
            round(x, 3),
            round(y, 3),
            "| STATUS:", response.status,
            "| ERROR:", result.error_code,
            "| PATH:", points
        )

        if (
            response.status == 4
            and result.error_code == 0
            and points >= 2
        ):
            accepted += 1
            print("KURTARMA_ROTA_ADAYI_BULUNDU")

    print("ONAYLANAN_ROTA_SAYISI:", accepted)
    print("MOTOR_KOMUTU_GONDERILMEDI")

try:
    main()
finally:
    node.destroy_node()
    rclpy.shutdown()
