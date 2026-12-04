import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

COMMAND_TIMEOUT = 0.5
SCAN_TIMEOUT = 1.0
STOP_DISTANCE = 0.80

MAX_LINEAR = 0.10
MAX_ANGULAR = 0.20


class SafetyWatchdog(Node):

    def __init__(self):
        super().__init__("rescue_safety_watchdog")

        self.last_command = None
        self.last_scan = None
        self.front_distance = None
        self.request = Twist()
        self.previous_state = None

        self.publisher = self.create_publisher(
            Twist, "/model/rescue_ugv/cmd_vel", 10
        )

        self.create_subscription(
            Twist,
            "/rescue_ugv/cmd_vel_request",
            self.on_command,
            10
        )

        self.create_subscription(
            LaserScan,
            "/rescue_ugv/scan",
            self.on_scan,
            qos_profile_sensor_data
        )

        self.create_timer(0.1, self.check_safety)

        self.get_logger().info(
            "LIDAR + SAFETY WATCHDOG BASLATILDI"
        )

    def on_command(self, msg):
        self.last_command = time.monotonic()

        self.request = Twist()

        # Simdilik geri hareketi devre disi birakiyoruz.
        self.request.linear.x = max(
            0.0, min(MAX_LINEAR, msg.linear.x)
        )

        self.request.angular.z = max(
            -MAX_ANGULAR,
            min(MAX_ANGULAR, msg.angular.z)
        )

    def on_scan(self, msg):
        self.last_scan = time.monotonic()

        distances = []

        for i, distance in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            angle = math.atan2(
                math.sin(angle), math.cos(angle)
            )

            if abs(angle) > math.radians(20):
                continue

            if math.isinf(distance) and distance > 0:
                distances.append(msg.range_max)

            elif (
                math.isfinite(distance)
                and msg.range_min <= distance <= msg.range_max
            ):
                distances.append(distance)

            else:
                # Gecersiz on sektor olcumu: guvenli dur.
                distances.append(0.0)

        self.front_distance = (
            min(distances) if distances else None
        )

    def check_safety(self):
        now = time.monotonic()
        output = Twist()

        scan_fresh = (
            self.last_scan is not None
            and now - self.last_scan < SCAN_TIMEOUT
        )

        command_fresh = (
            self.last_command is not None
            and now - self.last_command < COMMAND_TIMEOUT
        )

        if not scan_fresh or self.front_distance is None:
            state = "STOP_NO_LIDAR"

        elif self.front_distance <= STOP_DISTANCE:
            state = "STOP_OBSTACLE"

        elif not command_fresh:
            state = "STOP_NO_COMMAND"

        else:
            state = "ACTIVE"
            output.linear.x = self.request.linear.x
            output.angular.z = self.request.angular.z

        self.publisher.publish(output)

        if state != self.previous_state:
            self.get_logger().info(
                f"{state} | On mesafe: {self.front_distance}"
            )
            self.previous_state = state


def main():
    rclpy.init()
    node = SafetyWatchdog()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        for _ in range(5):
            node.publisher.publish(Twist())
            time.sleep(0.05)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
