import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist


BASE = Path.home() / "rescue_ugv"

BAG = BASE / "data/rosbags/vla_forward_003"
META = BASE / "data/vla_tasks/vla_forward_003.json"
LOG = BASE / "data/vla_tasks/vla_forward_003_record.log"

INSTRUCTION = "Onundeki alan guvenliyse ileri ilerle ve dur."

SPEED = 0.08
TARGET_DISTANCE = 0.40
MAX_DURATION = 8.0

BAG.parent.mkdir(parents=True, exist_ok=True)
META.parent.mkdir(parents=True, exist_ok=True)

if BAG.exists() or META.exists():
    raise SystemExit(
        "HATA: Demo 003 zaten mevcut. "
        "Eski kayitlar korunuyor."
    )


class DemoNode(Node):
    def __init__(self):
        super().__init__("vla_forward_demo_003")

        self.scan = None
        self.odom = None
        self.camera = None
        self.applied = None

        self.scan_time = 0
        self.odom_time = 0
        self.camera_time = 0
        self.applied_time = 0

        self.pub = self.create_publisher(
            Twist,
            "/rescue_ugv/cmd_vel_request",
            10
        )

        self.create_subscription(
            LaserScan,
            "/rescue_ugv/scan",
            self.on_scan,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Odometry,
            "/model/rescue_ugv/odometry",
            self.on_odom,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Image,
            "/rescue_ugv/camera",
            self.on_camera,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Twist,
            "/model/rescue_ugv/cmd_vel",
            self.on_applied,
            10
        )

    def on_scan(self, msg):
        self.scan = msg
        self.scan_time = time.monotonic()

    def on_odom(self, msg):
        self.odom = msg
        self.odom_time = time.monotonic()

    def on_camera(self, msg):
        self.camera = msg
        self.camera_time = time.monotonic()

    def on_applied(self, msg):
        self.applied = msg
        self.applied_time = time.monotonic()

    def pump(self, duration):
        end = time.monotonic() + duration

        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.03)

    def check_sensors(self):
        now = time.monotonic()

        for name, msg, updated in (
            ("LiDAR", self.scan, self.scan_time),
            ("Odometri", self.odom, self.odom_time),
            ("Kamera", self.camera, self.camera_time),
            ("Watchdog", self.applied, self.applied_time),
        ):
            if msg is None or now - updated > 1.0:
                raise RuntimeError(
                    f"{name} verisi yok veya guncel degil."
                )

        scan = self.scan

        if len(scan.ranges) < 300:
            raise RuntimeError("LiDAR taramasi eksik.")

        coverage = abs(
            scan.angle_increment * (len(scan.ranges) - 1)
        )

        if coverage < math.radians(350):
            raise RuntimeError("360 derece tarama eksik.")

        front = []
        all_ranges = []
        finite_count = 0

        for i, d in enumerate(scan.ranges):
            angle = (
                scan.angle_min
                + i * scan.angle_increment
            )

            if math.isinf(d) and d > 0:
                value = scan.range_max

            elif (
                math.isfinite(d)
                and scan.range_min <= d <= scan.range_max
            ):
                value = d
                finite_count += 1

            else:
                raise RuntimeError(
                    "Gecersiz LiDAR mesafesi."
                )

            all_ranges.append(value)

            if abs(angle) <= math.radians(20):
                front.append(value)

        if not front or finite_count == 0:
            raise RuntimeError("LiDAR olcumu yetersiz.")

        nearest_front = min(front)
        nearest_all = min(all_ranges)

        if nearest_front <= 1.5:
            raise RuntimeError(
                f"On engel yakin: {nearest_front:.3f} m"
            )

        if nearest_all <= 1.2:
            raise RuntimeError(
                f"Cevrede engel yakin: {nearest_all:.3f} m"
            )

        return nearest_front, nearest_all

    def pose(self):
        p = self.odom.pose.pose.position
        q = self.odom.pose.pose.orientation

        yaw = math.atan2(
            2 * (q.w*q.z + q.x*q.y),
            1 - 2 * (q.y*q.y + q.z*q.z)
        )

        return p.x, p.y, yaw

    def stop(self):
        msg = Twist()

        for _ in range(10):
            self.pub.publish(msg)
            self.pump(0.08)


def close_bag(process):
    if process is None or process.poll() is not None:
        return

    os.killpg(process.pid, signal.SIGINT)

    try:
        process.wait(timeout=12)

    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)

        try:
            process.wait(timeout=6)

        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(
                "Rosbag zorla kapandi; dosyayi kontrol et."
            )


rclpy.init()
node = DemoNode()

process = None
log = None
completed = False

start_pose = None
end_pose = None
duration = 0.0
distance = 0.0

try:
    print("=== VLA DEMO 003 ===", flush=True)
    print("Sensorler kontrol ediliyor...", flush=True)

    node.pump(2.0)

    watchdog_nodes = [
        name for name in node.get_node_names()
        if name == "rescue_safety_watchdog_v2"
    ]

    if len(watchdog_nodes) != 1:
        raise RuntimeError(
            "Tek Safety Watchdog V2 dogrulanamadi."
        )

    if (
        len(node.get_publishers_info_by_topic(
            "/model/rescue_ugv/cmd_vel"
        )) != 1
        or node.pub.get_subscription_count() != 1
    ):
        raise RuntimeError(
            "Hareket kontrol baglantilari hatali."
        )

    front, nearest = node.check_sensors()

    if (
        abs(node.applied.linear.x) > 0.001
        or abs(node.applied.angular.z) > 0.001
    ):
        raise RuntimeError("Robot zaten hareket ediyor.")

    print(f"On engel: {front:.3f} m")
    print(f"En yakin engel: {nearest:.3f} m")
    print("Safety Watchdog V2: BAGLI")

    command = [
        "ros2", "bag", "record",
        "-o", str(BAG),
        "/rescue_ugv/camera",
        "/rescue_ugv/scan",
        "/model/rescue_ugv/odometry",
        "/rescue_ugv/cmd_vel_request",
        "/model/rescue_ugv/cmd_vel",
    ]

    log = LOG.open("w")

    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    node.pump(1.5)

    if process.poll() is not None:
        raise RuntimeError("Rosbag baslatilamadi.")

    node.check_sensors()

    start_pose = node.pose()

    print(
        "Baslangic pozu:",
        tuple(round(v, 4) for v in start_pose),
        flush=True
    )

    print(
        "Kontrollu ileri hareket basliyor...",
        flush=True
    )

    cmd = Twist()
    cmd.linear.x = SPEED

    begin = time.monotonic()

    while True:
        front, nearest = node.check_sensors()

        x, y, yaw = node.pose()

        distance = math.hypot(
            x - start_pose[0],
            y - start_pose[1]
        )

        heading_change = math.atan2(
            math.sin(yaw - start_pose[2]),
            math.cos(yaw - start_pose[2])
        )

        duration = time.monotonic() - begin

        if abs(heading_change) > math.radians(12):
            raise RuntimeError(
                "Robot beklenenden fazla yon degistirdi."
            )

        if distance >= TARGET_DISTANCE:
            print("Hedef mesafeye ulasildi.")
            completed = True
            break

        if duration >= MAX_DURATION:
            print("Sure sinirina ulasildi.")
            break

        if duration > 3.0 and distance < 0.02:
            raise RuntimeError(
                "Robot ilerlemiyor. Hareket durduruldu."
            )

        if process.poll() is not None:
            raise RuntimeError(
                "Rosbag beklenmedik sekilde kapandi."
            )

        node.pub.publish(cmd)
        node.pump(0.10)

    node.stop()
    node.pump(1.0)

    end_pose = node.pose()

    distance = math.hypot(
        end_pose[0] - start_pose[0],
        end_pose[1] - start_pose[1]
    )

    print(
        f"Olculen ilerleme: {distance:.3f} m",
        flush=True
    )

    print(
        "Bitis pozu:",
        tuple(round(v, 4) for v in end_pose),
        flush=True
    )

finally:
    try:
        node.stop()
    finally:
        close_bag(process)

        if log is not None:
            log.close()

        node.destroy_node()
        rclpy.shutdown()


metadata = {
    "demo_id": "vla_forward_003",
    "instruction": INSTRUCTION,
    "language": "tr",
    "type": "scripted_teacher_demonstration",
    "requested_linear_x": SPEED,
    "requested_angular_z": 0.0,
    "target_distance_m": TARGET_DISTANCE,
    "measured_distance_m": distance,
    "start_pose": start_pose,
    "end_pose": end_pose,
    "max_duration_s": MAX_DURATION,
    "target_reached": completed,
    "safety_controller": "safety_watchdog_v2",
    "rosbag": str(BAG)
}

META.write_text(
    json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== ROSBAG KONTROLU ===")

result = subprocess.run(
    ["ros2", "bag", "info", str(BAG)],
    capture_output=True,
    text=True
)

print(result.stdout)

if result.returncode != 0:
    raise SystemExit(
        "Rosbag okunamadi:\n" + result.stderr
    )

print("Hedef mesafeye ulasildi:", completed)
print("VLA DEMO 003 KAYDI TAMAMLANDI")
print("Robot icin durma istegi gonderildi.")
