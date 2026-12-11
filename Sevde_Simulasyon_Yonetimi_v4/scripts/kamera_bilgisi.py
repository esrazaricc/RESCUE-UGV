#!/usr/bin/env python3
"""SEVDE | Kamera kalibrasyon bilgisi ve kamera cerceveleri (dunya dosyasina dokunmaz).

Gazebo, ayni baglantidaki kameralarin camera_info mesajlarini tek bir konuda karisik
yayinliyor ve asal noktayi cx = W/2 bildiriyor; olculen goruntu ise cx = (W-1)/2 ile
ortusuyor. Bu dugum:

  1) Her kamera icin AYRI camera_info yayinlar: <goruntu_konusu>/camera_info
       /rescue_ugv/camera/camera_info, /rescue_ugv/thermal/camera_info,
       /rescue_ugv/depth/camera_info, /aerial/rgb/camera_info, ...
     Ic parametreler dunya dosyasindan (cozunurluk, yatay FOV) hesaplanir; zaman
     damgasi her goruntu mesajinin damgasiyla aynidir.
  2) Statik TF yayinlar:
       rescue_ugv/chassis -> rescue_ugv/chassis/<kamera>          (Gazebo cercevesi, x ileri)
       rescue_ugv/chassis/<kamera> -> rescue_ugv/chassis/<kamera>_optical  (ROS optik, z ileri)
       world -> aerial_recon/sensor_link -> ... (hava kamerasi; world->map YAYINLANMAZ)
     camera_info frame_id = *_optical. Goruntu mesajlari Gazebo cercevesini tasir;
     iki cerceve arasindaki donusum TF'de mevcuttur.

Kullanim: kamera_bilgisi.py --dunya <dunya.sdf> [--ros-args -p use_sim_time:=true]
Motor konularina dokunmaz; yalnizca yeni camera_info konulari ve TF yayinlar.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "cevre_dogrulama"))
import ortak as O  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image, CameraInfo  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster  # noqa: E402

OPTICAL_RPY = (-math.pi / 2, 0.0, -math.pi / 2)   # x-ileri govde -> z-ileri optik
WORLD_FRAME = "world"


def quat_from_rpy(r, p, y):
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def matrix_to_rpy(R):
    """R = Rz(y) Ry(p) Rx(r) icin (r, p, y)."""
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2]); y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = 0.0; y = math.atan2(-R[0, 1], R[1, 1])
    return (r, p, y)


def camera_info_for(sensor, frame_id):
    K = O.intrinsics(sensor["width"], sensor["height"], sensor["hfov"])
    m = CameraInfo()
    m.header.frame_id = frame_id
    m.width, m.height = sensor["width"], sensor["height"]
    m.distortion_model = "plumb_bob"
    m.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    m.k = [K["fx"], 0.0, K["cx"], 0.0, K["fy"], K["cy"], 0.0, 0.0, 1.0]
    m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    m.p = [K["fx"], 0.0, K["cx"], 0.0, 0.0, K["fy"], K["cy"], 0.0, 0.0, 0.0, 1.0, 0.0]
    return m


class KameraBilgisi(Node):
    def __init__(self, world_file: Path):
        super().__init__("sevde_kamera_bilgisi")
        W = O.parse_world(world_file)
        qos_info = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.kameralar = []
        tfs = []
        now = self.get_clock().now().to_msg()

        def tf(parent, child, xyz, rpy):
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = parent
            t.child_frame_id = child
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in xyz)
            q = quat_from_rpy(*rpy)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            return t

        for model_name in (O.ROBOT_MODEL, O.AERIAL_MODEL):
            model = W["models"].get(model_name)
            if model is None:
                continue
            for s in model.sensors:
                if "width" not in s or not s.get("topic"):
                    continue
                link_frame = f"{model_name}/{s['link']}"
                sensor_frame = f"{link_frame}/{s['name']}"       # Gazebo goruntu frame_id sozlesmesi
                optical = f"{sensor_frame}_optical"
                p = s["pose_in_link"]
                tfs.append(tf(link_frame, sensor_frame, p[:3], p[3:]))
                tfs.append(tf(sensor_frame, optical, (0, 0, 0), OPTICAL_RPY))
                info = camera_info_for(s, optical)
                topic = s["topic"].rstrip("/") + "/camera_info"
                pub = self.create_publisher(CameraInfo, topic, qos_info)
                self.create_subscription(Image, s["topic"], lambda m, i=info, pb=pub: self._on_image(m, i, pb),
                                         qos_info if s["topic"].startswith("/aerial/") else qos_profile_sensor_data)
                self.kameralar.append({"konu": topic, "goruntu": s["topic"], "frame": optical,
                                       "fx": info.k[0], "cx": info.k[2], "cy": info.k[5]})
                self.get_logger().info(f"{topic}: fx={info.k[0]:.2f} cx={info.k[2]:.1f} cy={info.k[5]:.1f} frame={optical}")
            if model_name == O.AERIAL_MODEL:
                # Hava kamerasi statik: baglanti cercevesi dunyaya baglanir (world->map YAYINLANMAZ)
                done = set()
                for s in model.sensors:
                    if s["link"] in done or "t_world" not in s:
                        continue
                    done.add(s["link"])
                    T_link = np.array(s["t_world"]) @ np.linalg.inv(O.pose_to_matrix(s["pose_in_link"]))
                    tfs.append(tf(WORLD_FRAME, f"{model_name}/{s['link']}", T_link[:3, 3], matrix_to_rpy(T_link[:3, :3])))
        self.tf = StaticTransformBroadcaster(self)
        self.tf.sendTransform(tfs)
        self.tf_listesi = [(t.header.frame_id, t.child_frame_id) for t in tfs]
        self.get_logger().info(f"{len(self.kameralar)} kamera, {len(tfs)} statik TF yayinda")

    @staticmethod
    def _on_image(msg, info, pub):
        info.header.stamp = msg.header.stamp
        pub.publish(info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dunya", required=True)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=[sys.argv[0]] + ros_args)
    node = KameraBilgisi(Path(a.dunya))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
