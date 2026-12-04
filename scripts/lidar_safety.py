
#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class LidarSafety(Node):

    def __init__(self):
        super().__init__("lidar_safety")

        self.publisher = self.create_publisher(
            Twist, "/model/rescue_ugv/cmd_vel", 10
        )

        self.subscription = self.create_subscription(
            LaserScan, "/rescue_ugv/scan",
            self.scan_callback, 10
        )

        self.stop_distance = 0.8
        self.front_distance = None
        self.last_scan_time = None
        self.last_status = None

        self.timer = self.create_timer(
            0.1, self.control_robot
        )

        self.get_logger().info(
            "LiDAR guvenlik kontrolcusu hazir."
        )

    def scan_callback(self, msg):

        front_ranges = []
        total_front = 0
        unknown = False

        for i, distance in enumerate(msg.ranges):

            angle = (
                msg.angle_min +
                i * msg.angle_increment
            )

            if abs(angle) > math.radians(20):
                continue

            total_front += 1

            if math.isnan(distance):
                unknown = True

            elif math.isinf(distance):
                if distance > 0:
                    front_ranges.append(msg.range_max)
                else:
                    unknown = True

            elif distance < msg.range_min:
                unknown = True

            elif distance <= msg.range_max:
                front_ranges.append(distance)

            else:
                front_ranges.append(msg.range_max)

        if unknown or total_front == 0:
            self.front_distance = None
        elif len(front_ranges) == total_front:
            self.front_distance = min(front_ranges)
        else:
            self.front_distance = None

        self.last_scan_time = self.get_clock().now()

    def control_robot(self):

        cmd = Twist()

        if self.last_scan_time is None:
            status = "LiDAR bekleniyor"

        else:
            age = (
                self.get_clock().now()
                - self.last_scan_time
            ).nanoseconds / 1e9

            if age > 1.0:
                status = "LiDAR verisi eskidi"

            elif self.front_distance is None:
                status = "Gecersiz on olcum"

            elif self.front_distance < self.stop_distance:
                status = (
                    f"ENGEL: {self.front_distance:.2f} m"
                )

            else:
                status = (
                    f"ILERI: {self.front_distance:.2f} m"
                )
                cmd.linear.x = 0.10

        self.publisher.publish(cmd)

        if status != self.last_status:
            self.get_logger().info(status)
            self.last_status = status


def main():

    rclpy.init()
    node = LidarSafety()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.publisher.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

