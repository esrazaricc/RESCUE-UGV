import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

rclpy.init()

node = Node("rescue_turn_clearance_check")
messages = []

node.create_subscription(
    LaserScan,
    "/rescue_ugv/scan",
    lambda msg: messages.append(msg),
    qos_profile_sensor_data
)

deadline = time.monotonic() + 8

try:
    while not messages and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.5)

    if not messages:
        raise SystemExit("HATA: LiDAR verisi gelmedi.")

    scan = messages[-1]

    sectors = {
        "ON": [],
        "SOL": [],
        "SAG": [],
        "ARKA": []
    }

    for i, distance in enumerate(scan.ranges):
        if not math.isfinite(distance):
            continue

        if not scan.range_min <= distance <= scan.range_max:
            continue

        angle = scan.angle_min + i * scan.angle_increment

        angle = math.degrees(
            math.atan2(math.sin(angle), math.cos(angle))
        )

        if abs(angle) <= 15:
            sectors["ON"].append(distance)

        if 45 <= angle <= 135:
            sectors["SOL"].append(distance)

        if -135 <= angle <= -45:
            sectors["SAG"].append(distance)

        if abs(angle) >= 150:
            sectors["ARKA"].append(distance)

    print("\n=== RESCUE-UGV DONUS GUVENLIK KONTROLU ===")
    print("Toplam LiDAR olcumu:", len(scan.ranges))
    print("Sensor maksimum mesafesi:", scan.range_max)

    safe = True

    for name, values in sectors.items():
        if not values:
            print(f"{name}: GECERLI OLCUM YOK")
            safe = False
            continue

        nearest = min(values)

        print(
            f"{name}: {nearest:.3f} metre "
            f"({len(values)} olcum)"
        )

        if nearest < 1.2:
            safe = False

    print("\nSONUC:")

    if safe:
        print("On kontrol uygun gorunuyor.")
        print("Donus oncesi ek kontroller gerekli.")
    else:
        print("DONUS ICIN GUVENLIK ONAYI YOK.")
        print("Robot hareket ettirilmemeli.")

    print("\nRobot hareket ettirilmedi.")

finally:
    node.destroy_node()
    rclpy.shutdown()
