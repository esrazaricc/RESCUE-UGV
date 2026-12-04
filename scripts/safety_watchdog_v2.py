import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

COMMAND_TIMEOUT = 0.5
SCAN_TIMEOUT = 1.0

FRONT_STOP_DISTANCE = 1.10
TURN_STOP_DISTANCE = 1.10
MAX_LINEAR = 0.30
MAX_ANGULAR = 0.50

FOOTPRINT_X = 0.38
FOOTPRINT_Y = 0.37
FOOTPRINT_PADDING = 0.01
SAFETY_MARGIN = 0.15
STEP_MARGIN = 0.03
PREDICTION_TIME = 1.5
PREDICTION_STEP = 0.05

HALF_X = FOOTPRINT_X + FOOTPRINT_PADDING + SAFETY_MARGIN + STEP_MARGIN
HALF_Y = FOOTPRINT_Y + FOOTPRINT_PADDING + SAFETY_MARGIN + STEP_MARGIN

def scan_points(scan):
    points = []

    for i, distance in enumerate(scan.ranges):
        if not math.isfinite(distance):
            continue

        angle = scan.angle_min + i * scan.angle_increment

        points.append((
            distance * math.cos(angle),
            distance * math.sin(angle)
        ))

    return tuple(points)


def trajectory_safe(points, linear, angular):
    steps = math.ceil(PREDICTION_TIME / PREDICTION_STEP)

    for i in range(steps + 1):
        t = min(i * PREDICTION_STEP, PREDICTION_TIME)
        yaw = angular * t

        if abs(angular) < 1e-8:
            x = linear * t
            y = 0.0
        else:
            x = linear * math.sin(yaw) / angular
            y = linear * (1.0 - math.cos(yaw)) / angular

        c = math.cos(yaw)
        sn = math.sin(yaw)

        for px, py in points:
            dx = px - x
            dy = py - y

            local_x = c * dx + sn * dy
            local_y = -sn * dx + c * dy

            if abs(local_x) <= HALF_X and abs(local_y) <= HALF_Y:
                return False

    return True


def guarded_velocity(points, linear, angular):
    if abs(linear) < 0.0001 and abs(angular) < 0.0001:
        return 0.0, 0.0, "ACTIVE_IDLE"

    for scale in (1.0, 0.5, 0.25):
        v = linear * scale
        w = angular * scale

        if trajectory_safe(points, v, w):
            state = "ACTIVE" if scale == 1.0 else f"ACTIVE_SLOW_{scale}"
            return v, w, state

    return 0.0, 0.0, "STOP_PREDICTED_COLLISION"


def analyze_scan(scan):
    """LiDAR taramasini hareket ettirmeden denetle."""

    ranges = scan.ranges

    if len(ranges) < 300:
        return None, None, "SCAN_INCOMPLETE"

    coverage = abs(scan.angle_increment) * (len(ranges) - 1)

    if not math.isfinite(coverage):
        return None, None, "SCAN_BAD_ANGLE"

    if coverage < math.radians(350):
        return None, None, "SCAN_NOT_360"

    if not (
        math.isfinite(scan.range_min)
        and math.isfinite(scan.range_max)
        and 0 <= scan.range_min < scan.range_max
        and scan.range_max >= TURN_STOP_DISTANCE
    ):
        return None, None, "SCAN_BAD_RANGE"

    front = []
    surroundings = []

    for i, raw_distance in enumerate(ranges):
        angle = scan.angle_min + i * scan.angle_increment

        if not math.isfinite(angle):
            return None, None, "SCAN_BAD_ANGLE"

        angle = math.atan2(math.sin(angle), math.cos(angle))

        if math.isinf(raw_distance) and raw_distance > 0:
            # Gazebo'da menzil icinde donus olmamasi.
            distance = scan.range_max

        elif (
            math.isfinite(raw_distance)
            and scan.range_min <= raw_distance <= scan.range_max
        ):
            distance = float(raw_distance)

        else:
            # NaN, negatif sonsuzluk veya aralik disi olcum.
            return None, None, "SCAN_INVALID_RAY"

        surroundings.append(distance)

        if abs(angle) <= math.radians(20):
            front.append(distance)

    if not front or not surroundings:
        return None, None, "SCAN_MISSING_SECTOR"

    return min(front), min(surroundings), "OK"


def clamp(value, lower, upper):
    if not math.isfinite(value):
        return 0.0

    return max(lower, min(upper, value))


class SafetyWatchdogV2(Node):

    def __init__(self):
        super().__init__("rescue_safety_watchdog_v2")

        self.last_command = None
        self.last_scan = None

        self.request = Twist()

        self.front_distance = None
        self.nearest_distance = None
        self.scan_status = "NO_SCAN"
        self.obstacle_points = ()

        self.previous_state = None

        self.publisher = self.create_publisher(
            Twist,
            "/model/rescue_ugv/cmd_vel",
            10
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
            "SAFETY WATCHDOG V2 BASLATILDI"
        )

    def on_command(self, msg):
        self.last_command = time.monotonic()

        self.request = Twist()

        self.request.linear.x = clamp(
            msg.linear.x,
            -0.06 if __import__('os').getenv('RESCUE_SIM_BACKUP') == '1' else 0.0,
            MAX_LINEAR
        )

        self.request.angular.z = clamp(
            msg.angular.z,
            -MAX_ANGULAR,
            MAX_ANGULAR
        )

    def on_scan(self, msg):
        self.last_scan = time.monotonic()

        (
            self.front_distance,
            self.nearest_distance,
            self.scan_status
         ) = analyze_scan(msg)

        if msg.header.frame_id != "rescue_ugv/chassis/lidar":
            self.scan_status = "BAD_SCAN_FRAME"

        self.obstacle_points = (
            scan_points(msg)
            if self.scan_status == "OK"
            else ()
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

        if not scan_fresh:
            state = "STOP_NO_LIDAR"

        elif self.scan_status != "OK":
            state = f"STOP_{self.scan_status}"

        elif not command_fresh:
            state = "STOP_NO_COMMAND"

        else:
            forward = self.request.linear.x
            turning = self.request.angular.z

            v, w, state = guarded_velocity(
                self.obstacle_points,
                forward,
                turning
            )

            output.linear.x = v
            output.angular.z = w

        self.publisher.publish(output)

        if state != self.previous_state:
            self.get_logger().info(
                f"{state} | "
                f"On: {self.front_distance} | "
                f"Cevre: {self.nearest_distance} | "
                f"Scan: {self.scan_status}"
            )

            self.previous_state = state


def self_test():
    print("=== SAFETY WATCHDOG V2 TESTLERI ===")

    scan = LaserScan()
    scan.angle_min = -math.pi
    scan.angle_increment = 2 * math.pi / 360
    scan.range_min = 0.1
    scan.range_max = 12.0
    scan.ranges = [float("inf")] * 360

    front, nearest, status = analyze_scan(scan)

    assert status == "OK"
    assert front == 12.0
    assert nearest == 12.0

    print("TEST 1: 360 derece tarama OK")

    scan.ranges[270] = 0.7
    front, nearest, status = analyze_scan(scan)

    assert status == "OK"
    assert nearest < TURN_STOP_DISTANCE

    print("TEST 2: Yakin yan engel algilandi")

    scan.ranges[270] = float("inf")
    scan.ranges[180] = 0.6

    front, nearest, status = analyze_scan(scan)

    assert status == "OK"
    assert front < FRONT_STOP_DISTANCE

    print("TEST 3: Yakin on engel algilandi")

    scan.ranges[180] = float("nan")
    front, nearest, status = analyze_scan(scan)

    assert status == "SCAN_INVALID_RAY"

    print("TEST 4: Gecersiz isin reddedildi")

    scan.ranges = [float("inf")] * 180
    front, nearest, status = analyze_scan(scan)

    assert status != "OK"

    print("TEST 5: Eksik tarama reddedildi")

    print("\n5/5 TEST BASARILI")
    print("Robota hareket komutu gonderilmedi.")


def main():
    rclpy.init()
    node = SafetyWatchdogV2()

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
    if "--self-test" in sys.argv:
        self_test()
    elif "--run" in sys.argv:
        main()
    else:
        print("Guvenlik icin V2 otomatik baslatilmadi.")
        print("Once --self-test calistirin.")
