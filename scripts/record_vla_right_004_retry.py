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

BAG = BASE / "data/rosbags/vla_right_004_retry"
META = BASE / "data/vla_tasks/vla_right_004_retry.json"
LOG = BASE / "data/vla_tasks/vla_right_004_retry_record.log"

INSTRUCTION = (
    "Bulundugun yerde guvenli sekilde "
    "15 derece saga don ve dur."
)

TARGET_DEG = -15.0
ANGULAR_SPEED = -0.12
MAX_DURATION = 5.0
MIN_CLEARANCE = 1.5

if BAG.exists() or META.exists():
    raise SystemExit(
        "HATA: Demo 004 zaten mevcut. "
        "Eski veriler korunuyor."
    )

BAG.parent.mkdir(parents=True, exist_ok=True)
META.parent.mkdir(parents=True, exist_ok=True)


class DemoNode(Node):
    def __init__(self):
        super().__init__("vla_right_demo_004")

        self.scan = None
        self.odom = None
        self.camera = None
        self.applied = None

        self.updated = {}

        self.publisher = self.create_publisher(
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
        self.updated["lidar"] = time.monotonic()

    def on_odom(self, msg):
        self.odom = msg
        self.updated["odom"] = time.monotonic()

    def on_camera(self, msg):
        self.camera = msg
        self.updated["camera"] = time.monotonic()

    def on_applied(self, msg):
        self.applied = msg
        self.updated["watchdog"] = time.monotonic()

    def pump(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=0.03)

    def check_sensors(self):
        now = time.monotonic()

        for name in ("lidar", "odom", "camera", "watchdog"):
            if (
                name not in self.updated
                or now - self.updated[name] > 1.0
            ):
                raise RuntimeError(
                    f"{name}: veri yok veya guncel degil."
                )

        scan = self.scan

        if len(scan.ranges) < 300:
            raise RuntimeError("LiDAR taramasi eksik.")

        coverage = (
            abs(scan.angle_increment)
            * (len(scan.ranges) - 1)
        )

        if (
            not math.isfinite(coverage)
            or coverage < math.radians(350)
        ):
            raise RuntimeError("360 derece LiDAR kapsami eksik.")

        distances = []
        finite_count = 0

        for d in scan.ranges:
            if math.isinf(d) and d > 0:
                distances.append(scan.range_max)

            elif (
                math.isfinite(d)
                and scan.range_min <= d <= scan.range_max
            ):
                distances.append(d)
                finite_count += 1

            else:
                raise RuntimeError(
                    "Gecersiz LiDAR olcumu."
                )

        if finite_count == 0:
            raise RuntimeError(
                "Sonlu engel olcumu bulunamadi."
            )

        nearest = min(distances)

        if nearest <= MIN_CLEARANCE:
            raise RuntimeError(
                f"Engel cok yakin: {nearest:.3f} m"
            )

        return nearest

    def yaw(self):
        q = self.odom.pose.pose.orientation

        return math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y*q.y + q.z*q.z)
        )

    def stop(self):
        msg = Twist()

        for _ in range(10):
            self.publisher.publish(msg)
            self.pump(0.08)


def angle_difference(start, current):
    return math.atan2(
        math.sin(current - start),
        math.cos(current - start)
    )


def close_recording(process):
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
                "Rosbag zorla kapandi. "
                "Kayit butunlugu kontrol edilmeli."
            )


rclpy.init()
node = DemoNode()

process = None
log_file = None

start_yaw = None
end_yaw = None
measured_deg = None
target_reached = False
nearest_before = None

try:
    print("=== VLA DEMO 004: SAGA DONUS ===", flush=True)
    print("Sensorler kontrol ediliyor...", flush=True)

    node.pump(2.0)

    watchdog_count = node.get_node_names().count(
        "rescue_safety_watchdog_v2"
    )

    if watchdog_count != 1:
        raise RuntimeError(
            "Tek Safety Watchdog V2 dogrulanamadi."
        )

    if (
        len(node.get_publishers_info_by_topic(
            "/model/rescue_ugv/cmd_vel"
        )) != 1
        or node.publisher.get_subscription_count() < 1
    ):
        raise RuntimeError(
            "Hareket kontrol baglantilari hatali."
        )

    nearest_before = node.check_sensors()

    if (
        abs(node.applied.linear.x) > 0.001
        or abs(node.applied.angular.z) > 0.001
    ):
        raise RuntimeError(
            "Robot zaten hareket ediyor."
        )

    start_yaw = node.yaw()

    print(
        f"En yakin engel: {nearest_before:.3f} m",
        flush=True
    )

    print(
        f"Baslangic yonu: {math.degrees(start_yaw):.3f} derece",
        flush=True
    )

    print(
        "Safety Watchdog V2: BAGLI",
        flush=True
    )

    command = [
        "ros2", "bag", "record",
        "-o", str(BAG),
        "/rescue_ugv/camera",
        "/rescue_ugv/scan",
        "/model/rescue_ugv/odometry",
        "/rescue_ugv/cmd_vel_request",
        "/model/rescue_ugv/cmd_vel",
    ]

    log_file = LOG.open("w")

    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    node.pump(1.5)

    required_topics = [
        "/rescue_ugv/camera",
        "/rescue_ugv/scan",
        "/model/rescue_ugv/odometry",
        "/rescue_ugv/cmd_vel_request",
        "/model/rescue_ugv/cmd_vel",
    ]

    deadline = time.monotonic() + 20.0

    print("Rosbag abonelikleri bekleniyor...", flush=True)

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Rosbag erken kapandi.")

        log_text = LOG.read_text(
            encoding="utf-8",
            errors="replace"
        )

        missing = [
            topic for topic in required_topics
            if f"Subscribed to topic '{topic}'" not in log_text
        ]

        if not missing:
            print(
                "Rosbag: 5/5 kanal aboneligi hazir.",
                flush=True
            )
            break

        node.pump(0.25)

    else:
        raise RuntimeError(
            "Rosbag kanallari hazir degil: "
            + ", ".join(missing)
        )

    if process.poll() is not None:
        raise RuntimeError(
            "ROS 2 kaydi baslatilamadi."
        )

    node.check_sensors()
    start_yaw = node.yaw()

    print(
        "Kontrollu saga donus basliyor...",
        flush=True
    )

    turn = Twist()
    turn.angular.z = ANGULAR_SPEED

    begin = time.monotonic()

    while True:
        node.check_sensors()

        current_yaw = node.yaw()

        measured_deg = math.degrees(
            angle_difference(start_yaw, current_yaw)
        )

        elapsed = time.monotonic() - begin

        if measured_deg <= TARGET_DEG:
            target_reached = True
            print(
                "Hedef donus acisina ulasildi.",
                flush=True
            )
            break

        if measured_deg > 5.0:
            raise RuntimeError(
                "Robot beklenmeyen yone donuyor."
            )

        if elapsed >= MAX_DURATION:
            print(
                "Sure sinirina ulasildi.",
                flush=True
            )
            break

        if elapsed > 2.0 and measured_deg > -1.0:
            raise RuntimeError(
                "Robot beklenen saga donusu yapmiyor."
            )

        if process.poll() is not None:
            raise RuntimeError(
                "Rosbag beklenmedik sekilde kapandi."
            )

        if (
            len(node.get_publishers_info_by_topic(
                "/model/rescue_ugv/cmd_vel"
            )) != 1
            or node.publisher.get_subscription_count() < 1
        ):
            raise RuntimeError(
                "Hareket kontrol baglantisi degisti."
            )

        node.publisher.publish(turn)
        node.pump(0.10)

    node.stop()
    node.pump(1.0)

    end_yaw = node.yaw()

    measured_deg = math.degrees(
        angle_difference(start_yaw, end_yaw)
    )

    print(
        f"Son yon: {math.degrees(end_yaw):.3f} derece",
        flush=True
    )

    print(
        f"Olculen saga donus: {measured_deg:.3f} derece",
        flush=True
    )

finally:
    try:
        node.stop()
    finally:
        try:
            close_recording(process)
        finally:
            if log_file is not None:
                log_file.close()

            node.destroy_node()
            rclpy.shutdown()


metadata = {
    "demo_id": "vla_right_004_retry",
    "instruction": INSTRUCTION,
    "language": "tr",
    "type": "scripted_teacher_demonstration",
    "requested_linear_x": 0.0,
    "requested_angular_z": ANGULAR_SPEED,
    "target_yaw_change_deg": TARGET_DEG,
    "measured_yaw_change_deg": measured_deg,
    "initial_yaw_rad": start_yaw,
    "final_yaw_rad": end_yaw,
    "target_reached": target_reached,
    "minimum_preflight_distance_m": nearest_before,
    "safety_controller": "safety_watchdog_v2",
    "rosbag": str(BAG)
}

META.write_text(
    json.dumps(
        metadata,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n=== ROSBAG KONTROLU ===", flush=True)

result = subprocess.run(
    ["ros2", "bag", "info", str(BAG)],
    capture_output=True,
    text=True
)

print(result.stdout, flush=True)

if result.returncode != 0:
    raise SystemExit(
        "Rosbag okunamadi:\n" + result.stderr
    )

print("Hedef aciya ulasildi:", target_reached)
print("VLA DEMO 004 KAYDI TAMAMLANDI")
print("Robota durma istegi gonderildi.")
