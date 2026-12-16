#!/usr/bin/env python3
"""Sabit veri toplama kamerasi (sanal kamera duzenegi).

Esra'nin complex veri ureticisindeki gibi (generate_complex.py: rig_<view>, z=0.33) robotdan bagimsiz,
statik bir kamera modeli. RGB, termal ve derinlik sensorleri AYNI pozdadir; boylece termal insan maskesi
RGB ile piksel piksel hizalidir ve etiket icin kayma duzeltmesi gerekmez.

Kamera parametreleri dunya dosyasindaki robot sensorlerinden kopyalanir (front_camera, thermal_camera,
victim_depth_camera): 320x240, HFOV 1.3963 rad. Kazazedelerin yerleri degistirilmez; dunya dosyasi degistirilmez.
"""
import copy
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from paths import WORLD, WORLD_SDF, gz_service, rpy_to_quat

RIG = "data_rig"
TOPICS = {"rgb": f"/{RIG}/rgb", "thermal": f"/{RIG}/thermal", "depth": f"/{RIG}/depth"}


def _robot_sensors():
    w = ET.parse(WORLD_SDF).getroot().find("world")
    robot = w.find("model[@name='rescue_ugv']")
    return {s.get("name"): s for s in robot.iter("sensor")}


def rig_sdf(rate=5):
    sensors = _robot_sensors()
    model = ET.Element("model", name=RIG)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="sensor_link")
    for kind, src in (("rgb", "front_camera"), ("thermal", "thermal_camera"), ("depth", "victim_depth_camera")):
        s = copy.deepcopy(sensors[src])
        s.set("name", f"rig_{kind}")
        for tag in ("pose", "topic", "update_rate"):
            e = s.find(tag)
            if e is not None:
                s.remove(e)
        ET.SubElement(s, "pose").text = "0 0 0 0 0 0"
        ET.SubElement(s, "topic").text = TOPICS[kind]
        ET.SubElement(s, "update_rate").text = str(rate)
        ET.SubElement(s, "always_on").text = "true"
        cam = s.find("camera")
        for tag in ("camera_info_topic", "trigger_topic", "triggered", "save"):
            e = cam.find(tag)
            if e is not None:
                cam.remove(e)
        link.append(s)
    return '<sdf version="1.9">' + ET.tostring(model, encoding="unicode") + "</sdf>"


def _create(sdf, x, y, z, yaw=0.0, name=None):
    qx, qy, qz, qw = rpy_to_quat(0.0, 0.0, yaw)
    sdf = " ".join(sdf.split())          # protobuf metin formati: tirnak icinde satir sonu olamaz
    esc = sdf.replace("\\", "\\\\").replace('"', '\\"')
    nm = f'name: "{name}" ' if name else ""
    req = (f'sdf: "{esc}" {nm}allow_renaming: false pose {{ position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }} }}')
    return gz_service(f"/world/{WORLD}/create", "gz.msgs.EntityFactory", "gz.msgs.Boolean", req, 15000)


def set_pose(name, x, y, z, yaw):
    qx, qy, qz, qw = rpy_to_quat(0.0, 0.0, yaw)
    req = (f'name: "{name}" position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}')
    return gz_service(f"/world/{WORLD}/set_pose", "gz.msgs.Pose", "gz.msgs.Boolean", req)[0]


def to_array(msg, dtype, ch=1):
    dt = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch * dt.itemsize]
    a = a.copy().view(dt)
    return a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width)


class Rig:
    """Kamera duzenegini olusturur, ROS koprusunu baslatir, poza tasiyip senkron kare alir."""

    def __init__(self, log_dir):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        rclpy.init()
        self.rclpy = rclpy
        self.node = Node("data_rig_capture")
        from rosgraph_msgs.msg import Clock
        self.last = {}
        self.clock_s = None
        self.prev = None
        for k, t in TOPICS.items():
            self.node.create_subscription(Image, t, lambda m, key=k: self.last.__setitem__(key, m),
                                          qos_profile_sensor_data)
        self.node.create_subscription(Clock, "/clock", self._on_clock, 10)
        # Not: sensorlu modeli silip yeniden eklemek gz-sim render motorunu (Ogre) cokertiyor.
        # Bu yuzden duzenek bir kez eklenir ve silinmeden yeniden kullanilir.
        topics = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15).stdout
        if TOPICS["rgb"] not in topics:
            ok, out = _create(rig_sdf(), 0.0, 0.0, 0.33)
            if not ok:
                raise RuntimeError("RIG_SPAWN_FAILED " + out)
        args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in TOPICS.values()]
        args.append("/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock")
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.bridge = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args",
                                        "-r", "__node:=bridge_data_rig"],
                                       stdout=open(Path(log_dir) / "bridge_data_rig.log", "w"),
                                       stderr=subprocess.STDOUT)
        end = time.monotonic() + 30
        while time.monotonic() < end and (len(self.last) < 3 or self.clock_s is None):
            rclpy.spin_once(self.node, timeout_sec=0.1)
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

    def grab(self, x, y, z, yaw, settle_s=0.45, timeout_s=10.0):
        """Duzenegi poza tasir ve tasima SONRASINDA uretilmis, birbirine <=50 ms senkron uc kare dondurur.

        Duzeltme (2026-12-09): esik artik simulasyon saatine (/clock) gore kurulur. Onceki surum esigi son
        ISLENEN mesajin damgasina gore kuruyordu; kuyrukta bekleyen, tasimadan once uretilmis kareler bu yuzden
        'yeni' sayilabiliyordu (ardisik cekimlerde birebir ayni goruntu). Ek guvence: yeni karenin onceki
        cekimle RGB'si bayt olarak ayni olamaz; ayni kalirsa kare reddedilir (None + self.reject_reason).
        """
        self.reject_reason = None
        self._drain(0.1)                                   # biriken eski mesajlari tuket
        if not set_pose(RIG, x, y, z, yaw):
            self.reject_reason = "SET_POSE_FAILED"
            return None
        self._drain(0.05)
        t_set = self.clock_s                               # poz komutu tamamlandiktan sonraki simulasyon zamani
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            st = {k: self.stamp(m) for k, m in self.last.items()}
            if min(st.values()) < t_set + settle_s or max(st.values()) - min(st.values()) > 0.05:
                continue
            m = dict(self.last)
            raw = {k: bytes(v.data) for k, v in m.items()}
            # termal, insan/sicak cisim yokken her yerde ortam sicakligina kirpilir (her pozda ayni olabilir);
            # bu yuzden bayt esitligi RGB uzerinden kontrol edilir. Damga kontrolu uc sensore de uygulanir.
            if self.prev is not None and raw["rgb"] == self.prev["rgb"]:
                self.reject_reason = "STALE_SAME_AS_PREVIOUS"
                continue                                   # yeni kare bekle
            self.prev = raw
            self.reject_reason = None
            rgb = to_array(m["rgb"], np.uint8, 3)[:, :, ::-1].copy()      # BGR
            return {"rgb": rgb, "thermal_raw": to_array(m["thermal"], np.uint16),
                    "depth": to_array(m["depth"], np.float32), "stamp_s": st["rgb"], "pose_set_sim_s": t_set,
                    "sensor_stamps_s": st}
        self.reject_reason = self.reject_reason or "TIMEOUT"
        return None

    def close(self):
        self.bridge.terminate()
        self.bridge.wait(timeout=10)
        self.node.destroy_node()
        self.rclpy.shutdown()
