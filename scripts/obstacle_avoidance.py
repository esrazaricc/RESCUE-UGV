
#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class ObstacleAvoidance(Node):

    def __init__(self):
        super().__init__("obstacle_avoidance")

        self.publisher = self.create_publisher(
            Twist, "/model/rescue_ugv/cmd_vel", 10
        )

        self.subscription = self.create_subscription(
            LaserScan, "/rescue_ugv/scan",
            self.scan_callback, 10
        )

        self.stop_distance = 0.8
        self.clear_distance = 1.1
        self.side_clearance = 0.65

        self.front = None
        self.left = None
        self.right = None

        self.scan_ok = False
        self.last_scan_time = None

        # Once yalnizca yerinde donerek test edecegiz.
        self.allow_forward = False

        self.state = "STOP"
        self.turn_direction = 0

        self.timer = self.create_timer(
            0.1, self.control
        )

        self.get_logger().info(
            "Engelden kacinma pilotu baslatildi."
        )

    def sector_distance(self, msg, center, half_width):
        measurements = []

        for i, distance in enumerate(msg.ranges):
            angle = (
                msg.angle_min + i * msg.angle_increment
            )

            difference = (
                (angle - center + math.pi)
                % (2 * math.pi)
            ) - math.pi

            if abs(difference) > half_width:
                continue

            if math.isnan(distance) or distance == -math.inf:
                return None

            if distance < msg.range_min:
                return None

            if math.isinf(distance) or distance > msg.range_max:
                measurements.append(msg.range_max)
            else:
                measurements.append(distance)

        if not measurements:
            return None

        return min(measurements)

    def scan_callback(self, msg):
        self.front = self.sector_distance(
            msg, 0.0, math.radians(20)
        )
        self.left = self.sector_distance(
            msg, math.radians(60), math.radians(20)
        )
        self.right = self.sector_distance(
            msg, -math.radians(60), math.radians(20)
        )

        self.scan_ok = all(
            x is not None
            for x in (self.front, self.left, self.right)
        )

        self.last_scan_time = time.monotonic()

    def control(self):
        cmd = Twist()

        if (
            not self.scan_ok
            or self.last_scan_time is None
            or time.monotonic() - self.last_scan_time > 1.0
        ):
            self.state = "STOP"
            self.turn_direction = 0
            self.publisher.publish(cmd)
            return

        # Donerken on taraf iyice acilmadan durumu degistirme.
        if self.state == "TURN":
            if self.front >= self.clear_distance:
                self.state = "STOP"
                self.turn_direction = 0
            else:
                cmd.angular.z = 0.25 * self.turn_direction

        elif self.front < self.stop_distance:
            self.state = "STOP"

            if max(self.left, self.right) >= self.side_clearance:
                self.turn_direction = (
                    1 if self.left >= self.right else -1
                )
                self.state = "TURN"
                cmd.angular.z = 0.25 * self.turn_direction

        elif self.allow_forward:
            self.state = "FORWARD"
            cmd.linear.x = 0.08

        else:
            self.state = "STOP"

        self.publisher.publish(cmd)

    def stop(self):
        self.publisher.publish(Twist())


def main():
    rclpy.init()
    node = ObstacleAvoidance()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
