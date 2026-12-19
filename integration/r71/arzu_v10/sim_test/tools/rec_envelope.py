#!/usr/bin/env python3
"""Tani kaydi: /rescue/perception_v9 zarflarini (std_msgs/String JSON) satir satir jsonl.gz'ye yazar.
Ayrica her zarfta map->rescue_ugv/chassis TF'i (algilama karari icin kullanilmaz; yalniz tani).
  python3 rec_envelope.py OUT.jsonl.gz
"""
import gzip
import json
import sys

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import tf2_ros


class Rec(Node):
    def __init__(self, path):
        super().__init__("v91_envelope_recorder", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
        self.f = gzip.open(path, "wt")
        self.buf = tf2_ros.Buffer()
        self.tl = tf2_ros.TransformListener(self.buf, self)
        self.create_subscription(String, "/rescue/perception_v9", self.cb, 50)

    def cb(self, m):
        pose = None
        try:
            t = self.buf.lookup_transform("map", "rescue_ugv/chassis", rclpy.time.Time())
            q = t.transform.rotation
            import math
            pose = [t.transform.translation.x, t.transform.translation.y,
                    math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))]
        except Exception:
            pass
        self.f.write(json.dumps({"t": self.get_clock().now().nanoseconds, "amcl_pose": pose,
                                 "env": json.loads(m.data)}) + "\n")


def main():
    rclpy.init()
    n = Rec(sys.argv[1])
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):
        pass
    n.f.close()


if __name__ == "__main__":
    main()
