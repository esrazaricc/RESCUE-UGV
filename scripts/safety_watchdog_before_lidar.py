import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


TIMEOUT = 0.5
MAX_LINEAR = 0.10
MAX_ANGULAR = 0.20


def limit(value, maximum):
    return max(-maximum, min(maximum, value))


class SafetyWatchdog(Node):

    def __init__(self):
        super().__init__("rescue_safety_watchdog")

        self.last_command_time = None
        self.requested = Twist()
        self.last_state = None

        self.publisher = self.create_publisher(
            Twist,
            "/model/rescue_ugv/cmd_vel",
            10
        )

        self.subscription = self.create_subscription(
            Twist,
            "/rescue_ugv/cmd_vel_request",
            self.receive_command,
            10
        )

        self.timer = self.create_timer(
            0.1,
            self.check_safety
        )

        self.get_logger().info(
            "SAFETY WATCHDOG BASLATILDI"
        )

    def receive_command(self, msg):
        self.requested = Twist()

        self.requested.linear.x = limit(
            msg.linear.x, MAX_LINEAR
        )

        self.requested.angular.z = limit(
            msg.angular.z, MAX_ANGULAR
        )

        self.last_command_time = time.monotonic()

    def check_safety(self):
        fresh = (
            self.last_command_time is not None
            and time.monotonic() - self.last_command_time < TIMEOUT
        )

        command = Twist()

        if fresh:
            command.linear.x = self.requested.linear.x
            command.angular.z = self.requested.angular.z

        self.publisher.publish(command)

        state = "ACTIVE" if fresh else "STOP"

        if state != self.last_state:
            if fresh:
                self.get_logger().info(
                    "KOMUT AKTIF - HIZ SINIRLAMASI UYGULANIYOR"
                )
            else:
                self.get_logger().warn(
                    "FAILSAFE ACTIVE - ROBOTA DUR KOMUTU GONDERILIYOR"
                )

            self.last_state = state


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
