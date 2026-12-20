#!/usr/bin/env python3
"""Tani kaydi (yalniz degerlendirme): kara RGB/termal/derinlik + odometri + map->odom (AMCL) + gercek robot pozu.
Robot verilen merkez(ler)e --radius m'den yakinken, --hz hizinda ayni damgali uclu kareleri V7 ham formatinda yazar:
  OUT/frames/f_NNNNN.npz (rgb, thermal, depth), OUT/frames.jsonl, OUT/odometry.jsonl, OUT/tf_map_odom.jsonl
Gercek poz = baslangic pozu + Gazebo odometrisi (yalniz degerlendirme).
  python3 rec_raw_ground.py OUT --center X Y [--center X Y] --radius 5 --hz 5 --world W
"""
import argparse
import json
import math
import threading
from pathlib import Path

import numpy as np
import rclpy
import rclpy.duration
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import tf2_ros

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--center", nargs=2, type=float, action="append", required=True)
ap.add_argument("--radius", type=float, default=5.0)
ap.add_argument("--hz", type=float, default=5.0)
ap.add_argument("--world", default="rescue_disaster_30x30_v4")
A = ap.parse_args()


def img(m, kind):
    if kind == "rgb":
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        return a[:, :, ::-1].copy() if m.encoding.lower().startswith("bgr") else a.copy()
    if kind == "thermal":
        return np.frombuffer(bytes(m.data), np.dtype("<u2")).reshape(m.height, -1)[:, :m.width].astype(np.uint16)
    a = np.frombuffer(bytes(m.data), np.dtype("<f4")).reshape(m.height, -1)[:, :m.width].astype(np.float32)
    return a


def stamp(m):
    return m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec


class Rec(Node):
    def __init__(self):
        super().__init__("v91_raw_recorder", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.out = Path(A.out)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.ff = open(self.out / "frames.jsonl", "a")
        self.fo = open(self.out / "odometry.jsonl", "a")
        self.ft = open(self.out / "tf_map_odom.jsonl", "a")
        self.buf = tf2_ros.Buffer()
        self.tl = tf2_ros.TransformListener(self.buf, self)
        self.last = {}
        self.n, self.last_save = 0, 0
        self.pose = None
        for k, t in (("rgb", "/rescue_ugv/camera"), ("thermal", "/rescue_ugv/thermal"), ("depth", "/rescue_ugv/depth")):
            self.create_subscription(Image, t, lambda m, k=k: self.on_img(k, m), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/model/rescue_ugv/odometry", self.on_odom, 20)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.fo.write(json.dumps({"stamp_ns": stamp(m), "frame_id": m.header.frame_id, "child_frame_id": m.child_frame_id,
                                  "xyz": [p.x, p.y, p.z], "quat_xyzw": [q.x, q.y, q.z, q.w]}) + "\n")

    def map_pose(self):
        try:
            t = self.buf.lookup_transform("map", "rescue_ugv/chassis", rclpy.time.Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:
            return None

    def on_img(self, k, m):
        self.last[k] = m
        if len(self.last) < 3:
            return
        st = {kk: stamp(v) for kk, v in self.last.items()}
        if len(set(st.values())) != 1:
            return
        s = st["rgb"]
        if s - self.last_save < 1e9 / A.hz:
            return
        p = self.map_pose()
        if p is None or min(math.dist(p, c) for c in A.center) > A.radius:
            return
        try:
            t = self.buf.lookup_transform("map", "rescue_ugv/odom", rclpy.time.Time(nanoseconds=s),
                                          rclpy.duration.Duration(seconds=0.1))
            tr, q = t.transform.translation, t.transform.rotation
            self.ft.write(json.dumps({"stamp_ns": s, "xyz": [tr.x, tr.y, tr.z], "quat_xyzw": [q.x, q.y, q.z, q.w]}) + "\n")
        except Exception:
            return
        self.last_save = s
        f = f"frames/f_{self.n:05d}.npz"
        np.savez_compressed(self.out / f, rgb=img(self.last["rgb"], "rgb"), thermal=img(self.last["thermal"], "thermal"),
                            depth=img(self.last["depth"], "depth"))
        self.ff.write(json.dumps({"index": self.n, "file": f, "stamp_ns": s,
                                  "sensor_stamps_ns": {"rgb": s, "thermal": s, "depth": s}}) + "\n")
        self.ff.flush()
        self.n += 1


def main():
    rclpy.init()
    n = Rec()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    for f in (n.ff, n.fo, n.ft):
        f.close()


if __name__ == "__main__":
    main()
