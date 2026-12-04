
import math
import rclpy
from sensor_msgs.msg import LaserScan

rclpy.init()
node = rclpy.create_node("lidar_directions")

def callback(msg):

    directions = {
        "ON": 0,
        "SOL": 90,
        "SAG": -90,
        "ARKA": 180
    }

    print("\nLiDAR YON ANALIZI")

    for name, center in directions.items():

        values = []

        for i, distance in enumerate(msg.ranges):

            angle = math.degrees(
                msg.angle_min + i * msg.angle_increment
            )

            difference = (
                (angle - center + 180) % 360
            ) - 180

            if abs(difference) <= 20:
                values.append(distance)

        valid = [
            d for d in values
            if math.isfinite(d)
            and msg.range_min <= d <= msg.range_max
        ]

        infinite = sum(
            math.isinf(d) for d in values
        )

        nearest = (
            round(min(valid), 3)
            if valid else "YOK"
        )

        print(
            f"{name}: "
            f"en yakin={nearest} m, "
            f"inf={infinite}, "
            f"toplam={len(values)}"
        )

    global done
    done = True


done = False

node.create_subscription(
    LaserScan,
    "/rescue_ugv/scan",
    callback,
    10
)

while rclpy.ok() and not done:
    rclpy.spin_once(node, timeout_sec=1.0)

node.destroy_node()
rclpy.shutdown()
