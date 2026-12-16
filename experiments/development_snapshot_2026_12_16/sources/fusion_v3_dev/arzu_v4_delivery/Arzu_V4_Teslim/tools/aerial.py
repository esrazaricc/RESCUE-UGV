"""Hava kamerası (Sevde'nin dünyası: aerial_recon, (0,0,30), aşağı bakış, 640x640, HFOV 60°, 1 Hz).

Kamera hareket ettirilmez: gerçek görevdeki pozuyla çekilir. Sahne (insanlar/örtücüler/ışık) değiştirildikten sonra
yalnız simülasyon saatine göre değişiklikten SONRA üretilmiş ve birbirine senkron (<=50 ms) RGB/termal/derinlik kabul
edilir (önceki işte bulunan eski kare hatasına karşı aynı koruma).
"""
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from rig import to_array

TOPICS = {"rgb": "/aerial/rgb", "thermal": "/aerial/thermal", "depth": "/aerial/depth"}
W = H = 640
HFOV = 1.0471975511965976
FX = FY = (W / 2) / math.tan(HFOV / 2)
CX, CY = (W - 1) / 2, (H - 1) / 2         # Sevde: görüntü cx=(W-1)/2 ile örtüşüyor
CAM_XYZ = [0.0, 0.0, 30.0]


def set_camera_center(x, y):
    """Eğitimde kullanılmamış dünyalarda serbest-zemin haritası için eklenen yukarıdan derinlik kamerasının merkezi."""
    CAM_XYZ[0], CAM_XYZ[1] = x, y


def world_to_pixel(x, y, z=0.0):
    """Aşağı bakan kamera: görüntü yukarısı = dünya +x, sağı = dünya -y (bilinen 3 kazazedeyle doğrulandı)."""
    d = CAM_XYZ[2] - z
    return CX - FX * (y - CAM_XYZ[1]) / d, CY - FY * (x - CAM_XYZ[0]) / d


def pixel_to_world(u, v, z=0.0):
    d = CAM_XYZ[2] - z
    return CAM_XYZ[0] - (v - CY) * d / FY, CAM_XYZ[1] - (u - CX) * d / FX


class AerialCam:
    def __init__(self, log_dir, node=None):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image
        self.rclpy = rclpy
        if node is None:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("aerial_capture")
        self.node = node
        self.last, self.clock_s, self.prev = {}, None, None
        for k, t in TOPICS.items():
            self.node.create_subscription(Image, t, lambda m, key=k: self.last.__setitem__(key, m),
                                          qos_profile_sensor_data)
        self.node.create_subscription(Clock, "/clock", self._on_clock, 10)
        args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in TOPICS.values()]
        args.append("/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock")
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.bridge = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args",
                                        "-r", "__node:=bridge_aerial"],
                                       stdout=open(Path(log_dir) / "bridge_aerial.log", "w"), stderr=subprocess.STDOUT)
        end = time.monotonic() + 40
        while time.monotonic() < end and (len(self.last) < 3 or self.clock_s is None):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if len(self.last) < 3:
            raise RuntimeError("AERIAL_NO_FRAMES " + str(list(self.last)))

    def _on_clock(self, m):
        self.clock_s = m.clock.sec + m.clock.nanosec * 1e-9

    @staticmethod
    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def _drain(self, wall_s):
        end = time.monotonic() + wall_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)

    def grab(self, settle_s=0.3, timeout_s=20.0, allow_same=False):
        """Çağrılmadan hemen önce sahne değiştirilmiş olmalı. Değişiklikten sonra üretilmiş ilk senkron üçlüyü döndürür."""
        self.reject_reason = None
        self._drain(0.05)
        t_set = self.clock_s
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            st = {k: self.stamp(m) for k, m in self.last.items()}
            if min(st.values()) < t_set + settle_s or max(st.values()) - min(st.values()) > 0.05:
                continue
            m = dict(self.last)
            raw = bytes(m["rgb"].data)
            if not allow_same and self.prev is not None and raw == self.prev:
                self.reject_reason = "STALE_SAME_AS_PREVIOUS"
                continue
            self.prev = raw
            return {"rgb": to_array(m["rgb"], np.uint8, 3)[:, :, ::-1].copy(),
                    "thermal_raw": to_array(m["thermal"], np.uint16),
                    "depth": to_array(m["depth"], np.float32), "stamp_s": st["rgb"], "scene_set_sim_s": t_set,
                    "sensor_stamps_s": st}
        self.reject_reason = self.reject_reason or "TIMEOUT"
        return None

    def close(self):
        self.bridge.terminate()
        self.bridge.wait(timeout=10)
