#!/usr/bin/env python3
"""V3 sensor duzenegi (rig): robotun RGB + termal + derinlik kameralarinin kopyasi, robota hareket komutu VERMEZ.

Sensor tanimlari (320x240, HFOV 1.3962634 rad, near 0.1 m, far 30 m, termal eklenti ayarlari) Esra'nin kalibre
dunyasindaki robottan kopyalanir: worlds/robot_sensor_source_odom_calib_v1.sdf
(RESCUE-UGV origin/main ac6fbc0: sevde_delivery/worlds/rescue_thermal_world_aerial_odom_calib_v1.sdf).
Robotta uc sensor de sasiye gore (0.36, 0, 0.12) m'dedir; rig'de de uc sensor ayni pozdadir.

Arzu V4 rig.py'den uyarlandi: dunya adi parametre, sensor kaynagi kalibre robot, poz roll/pitch/yaw.
"""
import copy
import math
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SENSOR_SOURCE = HERE.parent / "worlds/robot_sensor_source_odom_calib_v1.sdf"
RIG = "v3_sensor_rig"
TOPICS = {"rgb": f"/{RIG}/rgb", "thermal": f"/{RIG}/thermal", "depth": f"/{RIG}/depth"}
SRC_NAMES = {"rgb": "front_camera", "thermal": "thermal_camera", "depth": "victim_depth_camera"}
# V6: robotun gpu_lidar sensoru (sasiye gore 0 0 0.12, 1440 ornek, 45 m) ayri statik modelde; gercek slam_toolbox icin
LIDAR_RIG = "v6_lidar_rig"
LIDAR_TOPIC = f"/{LIDAR_RIG}/scan"


def rpy_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def gz_service(service, reqtype, reptype, req, timeout_ms=5000):
    cmd = ["gz", "service", "-s", service, "--reqtype", reqtype, "--reptype", reptype,
           "--timeout", str(timeout_ms), "--req", req]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000 + 5)
    return "data: true" in r.stdout, r.stdout + r.stderr


def robot_sensors():
    w = ET.parse(SENSOR_SOURCE).getroot().find("world")
    robot = w.find("model[@name='rescue_ugv']")
    return {s.get("name"): s for s in robot.iter("sensor")}


def robot_camera_offset():
    """Kamera pozu sasiye gore (x, y, z) ve uc sensorun ayni pozda oldugu denetimi."""
    s = robot_sensors()
    poses = {k: tuple(float(v) for v in s[n].find("pose").text.split()) for k, n in SRC_NAMES.items()}
    if len(set(poses.values())) != 1:
        raise RuntimeError(f"sensor poses differ: {poses}")
    p = poses["rgb"]
    if any(abs(a) > 1e-9 for a in p[3:]):
        raise RuntimeError(f"camera has rotation in source robot: {p}")
    return p[:3]


def rig_sdf(rate=10):
    sensors = robot_sensors()
    model = ET.Element("model", name=RIG)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="sensor_link")
    for kind, src in SRC_NAMES.items():
        s = copy.deepcopy(sensors[src])
        s.set("name", f"rig_{kind}")
        for tag in ("pose", "topic", "update_rate", "gz_frame_id"):
            e = s.find(tag)
            if e is not None:
                s.remove(e)
        ET.SubElement(s, "pose").text = "0 0 0 0 0 0"
        ET.SubElement(s, "topic").text = TOPICS[kind]
        ET.SubElement(s, "update_rate").text = str(rate)
        ET.SubElement(s, "always_on").text = "true"
        cam = s.find("camera")
        for tag in ("camera_info_topic", "trigger_topic", "triggered", "save", "optical_frame_id"):
            e = cam.find(tag)
            if e is not None:
                cam.remove(e)
        link.append(s)
    return '<sdf version="1.9">' + ET.tostring(model, encoding="unicode") + "</sdf>"


def lidar_sdf(rate=10):
    s = copy.deepcopy(robot_sensors()["lidar"])
    s.set("name", "rig_lidar")
    for tag in ("pose", "topic", "update_rate", "enable_metrics"):
        e = s.find(tag)
        if e is not None:
            s.remove(e)
    ET.SubElement(s, "pose").text = "0 0 0 0 0 0"
    ET.SubElement(s, "topic").text = LIDAR_TOPIC
    ET.SubElement(s, "update_rate").text = str(rate)
    ET.SubElement(s, "always_on").text = "true"
    model = ET.Element("model", name=LIDAR_RIG)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="sensor_link")
    link.append(s)
    return '<sdf version="1.9">' + ET.tostring(model, encoding="unicode") + "</sdf>"


def lidar_offset():
    p = tuple(float(v) for v in robot_sensors()["lidar"].find("pose").text.split())
    if any(abs(a) > 1e-9 for a in p[3:]):
        raise RuntimeError(f"lidar has rotation in source robot: {p}")
    return p[:3]


def create(world, sdf, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, timeout_ms=30000):
    qx, qy, qz, qw = rpy_to_quat(roll, pitch, yaw)
    sdf = " ".join(sdf.split())
    esc = sdf.replace("\\", "\\\\").replace('"', '\\"')
    req = (f'sdf: "{esc}" allow_renaming: false pose {{ position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }} }}')
    return gz_service(f"/world/{world}/create", "gz.msgs.EntityFactory", "gz.msgs.Boolean", req, timeout_ms)


def set_pose(world, name, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    qx, qy, qz, qw = rpy_to_quat(roll, pitch, yaw)
    req = (f'name: "{name}" position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}')
    for k in range(4):
        if gz_service(f"/world/{world}/set_pose", "gz.msgs.Pose", "gz.msgs.Boolean", req)[0]:
            return True
        time.sleep(0.5 + k)
    return False


def to_array(msg, dtype, ch=1):
    dt = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch * dt.itemsize]
    a = a.copy().view(dt)
    return a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)


class Rig:
    """Duzenegi bir kez ekler (sensorlu model silinip eklenince render motoru cokebiliyor), ROS koprusunu baslatir,
    poza tasiyip tasima SONRASINDA uretilmis, birbirine <= 50 ms senkron uc kare dondurur."""

    def __init__(self, world, log_dir, lidar=False):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, LaserScan
        rclpy.init()
        self.lidar = lidar
        self.scan = None
        self.rclpy, self.world = rclpy, world
        self.node = Node("v3_rig_capture")
        self.last, self.clock_s, self.prev = {}, None, None
        for k, t in TOPICS.items():
            self.node.create_subscription(Image, t, lambda m, key=k: self.last.__setitem__(key, m),
                                          qos_profile_sensor_data)
        self.node.create_subscription(Clock, "/clock", self._on_clock, 10)
        if lidar:
            self.node.create_subscription(LaserScan, LIDAR_TOPIC, lambda m: setattr(self, "scan", m),
                                          qos_profile_sensor_data)
        topics = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15).stdout
        if TOPICS["rgb"] not in topics:
            ok, out = create(world, rig_sdf(), 0.0, 0.0, 0.33)
            if not ok:
                raise RuntimeError("RIG_SPAWN_FAILED " + out)
        if lidar and LIDAR_TOPIC not in topics:
            ok, out = create(world, lidar_sdf(), 0.0, 0.0, 0.33)
            if not ok:
                raise RuntimeError("LIDAR_RIG_SPAWN_FAILED " + out)
        args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in TOPICS.values()]
        if lidar:
            args.append(f"{LIDAR_TOPIC}@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan")
        args.append("/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock")
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.bridge = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args",
                                        "-r", "__node:=bridge_v3_rig"],
                                       stdout=open(Path(log_dir) / "bridge_v3_rig.log", "w"), stderr=subprocess.STDOUT)
        end = time.monotonic() + 40
        while time.monotonic() < end and (len(self.last) < 3 or self.clock_s is None
                                          or (lidar and self.scan is None)):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if lidar and self.scan is None:
            raise RuntimeError("LIDAR_NO_SCAN")
        if len(self.last) < 3 or self.clock_s is None:
            raise RuntimeError("RIG_NO_FRAMES " + str(list(self.last)) + " clock=" + str(self.clock_s))

    def _on_clock(self, m):
        self.clock_s = m.clock.sec + m.clock.nanosec * 1e-9

    @staticmethod
    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def _drain(self, wall_s):
        end = time.monotonic() + wall_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)

    def grab(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, settle_s=0.25, timeout_s=10.0, lidar_pose=None):
        self.reject_reason = None
        pose = (round(x, 6), round(y, 6), round(z, 6), round(roll, 6), round(pitch, 6), round(yaw, 6))
        same_pose = pose == getattr(self, "prev_pose", None)   # robot duruyorsa ayni goruntu gecerlidir
        self.prev_pose = pose
        self._drain(0.05)
        if not set_pose(self.world, RIG, x, y, z, roll, pitch, yaw):
            self.reject_reason = "SET_POSE_FAILED"
            return None
        if self.lidar and not set_pose(self.world, LIDAR_RIG, *lidar_pose):
            self.reject_reason = "LIDAR_SET_POSE_FAILED"
            return None
        self._drain(0.03)
        t_set = self.clock_s
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            st = {k: self.stamp(m) for k, m in self.last.items()}
            if min(st.values()) < t_set + settle_s or max(st.values()) - min(st.values()) > 0.05:
                continue
            if self.lidar and (self.scan is None or self.stamp(self.scan) < t_set + settle_s):
                continue
            m = dict(self.last)
            raw = {k: bytes(v.data) for k, v in m.items()}
            if self.prev is not None and raw["rgb"] == self.prev["rgb"] and not same_pose:
                self.reject_reason = "STALE_SAME_AS_PREVIOUS"
                continue
            self.prev = raw
            self.reject_reason = None
            enc = m["rgb"].encoding
            rgb = to_array(m["rgb"], np.uint8, 3)
            if enc.lower().startswith("bgr"):
                rgb = rgb[:, :, ::-1].copy()
            return {"rgb": rgb, "rgb_encoding": enc, "thermal": to_array(m["thermal"], np.uint16),
                    "thermal_encoding": m["thermal"].encoding, "depth": to_array(m["depth"], np.float32),
                    "depth_encoding": m["depth"].encoding, "sim_stamps_s": st, "pose_set_sim_s": t_set,
                    "scan": None if not self.lidar else {
                        "ranges": np.asarray(self.scan.ranges, np.float32), "angle_min": self.scan.angle_min,
                        "angle_max": self.scan.angle_max, "angle_increment": self.scan.angle_increment,
                        "range_min": self.scan.range_min, "range_max": self.scan.range_max,
                        "sim_stamp_s": self.stamp(self.scan)}}
        self.reject_reason = self.reject_reason or "TIMEOUT"
        return None

    def close(self):
        self.bridge.terminate()
        self.bridge.wait(timeout=10)
        self.node.destroy_node()
        self.rclpy.shutdown()
