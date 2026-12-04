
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
            Twist,
            "/model/rescue_ugv/cmd_vel",
            10
        )

        self.subscription = self.create_subscription(
            LaserScan,
            "/rescue_ugv/scan",
            self.scan_callback,
            10
        )

        self.stop_distance = 0.8
        self.front_distance = None
        self.last_scan_time = None

        self.timer = self.create_timer(
            0.1, self.control_robot
        )

        self.get_logger().info(
            "LiDAR guvenlik kontrolcusu baslatildi."
        )

    def scan_callback(self, msg):
        front_ranges = []

        for i, distance in enumerate(msg.ranges):

            angle = msg.angle_min + i * msg.angle_increment

            # Robotun onundeki +/- 20 derece
            if abs(angle) <= math.radians(20):

                if (
                    math.isfinite(distance)
                    and msg.range_min <= distance <= msg.range_max
                ):
                    front_ranges.append(distance)

        self.front_distance = (
            min(front_ranges) if front_ranges else None
        )
        self.last_scan_time = self.get_clock().now()

    def control_robot(self):

        cmd = Twist()

        # Sensor verisi yoksa veya eskidiyse dur.
        if self.last_scan_time is None:
            self.publisher.publish(cmd)
            return

        age = (
            self.get_clock().now()
            - self.last_scan_time
        ).nanoseconds / 1e9

        if age > 1.0:
            self.publisher.publish(cmd)
            return

        if self.front_distance is None:
            self.publisher.publish(cmd)
            return

        if self.front_distance < self.stop_distance:
            self.get_logger().info(
                f"ENGEL! Mesafe: {self.front_distance:.2f} m"
            )
            cmd.linear.x = 0.0
        else:
            cmd.linear.x = 0.10

        self.publisher.publish(cmd)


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
