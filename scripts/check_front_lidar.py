
import math
import rclpy
from sensor_msgs.msg import LaserScan

rclpy.init()

node = rclpy.create_node("check_front_lidar")

def callback(msg):
    front = []

    for i, distance in enumerate(msg.ranges):
        angle = msg.angle_min + i * msg.angle_increment

        if abs(angle) <= math.radians(20):
            if math.isfinite(distance):
                front.append(distance)

    print("\nLiDAR ON SEKTOR KONTROLU")
    print("Toplam olcum:", len(msg.ranges))
    print("On taraftaki gecerli olcum:", len(front))

    if front:
        print("En yakin engel:", round(min(front), 3), "metre")
    else:
        print("On tarafta gecerli mesafe olcumu yok.")

    global received
    received = True

received = False

node.create_subscription(
    LaserScan,
    "/rescue_ugv/scan",
    callback,
    10
)

while rclpy.ok() and not received:
    rclpy.spin_once(node, timeout_sec=1.0)

node.destroy_node()
rclpy.shutdown()
