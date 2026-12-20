#!/usr/bin/env python3
"""V10 VLA sensor arayuzu: hava ve kara araclarinin RGB / termal / derinlik + konum verisini SUREKLI ve ZAMAN UYUMLU verir.

Her arac icin ayni damgali (en fazla max_skew_s farkli) RGB + termal + derinlik uclusu bulunur; aracin pozu karenin
zaman damgasinda TF'ten alinir (kara: map -> rescue_ugv/chassis, AMCL + odometri; hava: world -> optik ve
registration.json ile map). Uclu ve poz AYNI header.stamp ile yeniden yayinlanir; ozet JSON ayrica verilir.
Poz bulunamazsa uclu yayinlanmaz (eksik poz ile veri verilmez), sayac artar.

Cikis (her arac icin; ARAC = ground | aerial):
  /rescue/vla/ARAC/rgb, /thermal, /depth   sensor_msgs/Image   (giris kodlamasi aynen, header.stamp = uclu damgasi)
  /rescue/vla/ARAC/pose                    geometry_msgs/PoseStamped (frame map, ayni damga)
  /rescue/vla/sensor_sync                  std_msgs/String JSON (asagidaki 'bundle')
QoS: goruntuler sensor_data (best effort, depth 5); poz ve JSON reliable depth 10.
"""
import json
import math
from collections import deque

import rclpy
import rclpy.duration
import rclpy.time
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

SCHEMA = "rescue_vla_sensor_bundle_v1"
P = {
    "ground_rgb": "/rescue_ugv/camera", "ground_thermal": "/rescue_ugv/thermal", "ground_depth": "/rescue_ugv/depth",
    "aerial_rgb": "/aerial/rgb", "aerial_thermal": "/aerial/thermal", "aerial_depth": "/aerial/depth",
    "map_frame": "map", "ground_base_frame": "rescue_ugv/chassis",
    "aerial_world_frame": "world", "aerial_optical_frame": "aerial_recon/sensor_link/aerial_rgb_optical",
    "registration_json": "", "max_skew_s": 0.05, "tf_timeout_s": 0.2, "max_rate_hz": 5.0,
}


def _ns(st):
    return int(st.sec) * 10**9 + int(st.nanosec)


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Bridge(Node):
    def __init__(self):
        super().__init__("vla_sensor_bridge")
        for k, v in P.items():
            self.declare_parameter(k, v)
        self.p = {k: self.get_parameter(k).value for k in P}
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self, spin_thread=True)
        self.reg = self._load_reg()
        self.buf = {s: {k: deque(maxlen=10) for k in ("rgb", "thermal", "depth")} for s in ("ground", "aerial")}
        self.pub = {}
        self.last_out = {"ground": 0, "aerial": 0}
        self.seq = {"ground": 0, "aerial": 0}
        self.stats = {s: {"bundles": 0, "pose_missing": 0} for s in ("ground", "aerial")}
        for s in ("ground", "aerial"):
            for k in ("rgb", "thermal", "depth"):
                self.pub[(s, k)] = self.create_publisher(Image, f"/rescue/vla/{s}/{k}", qos_profile_sensor_data)
                self.create_subscription(Image, self.p[f"{s}_{k}"], lambda m, s=s, k=k: self._img(s, k, m),
                                         qos_profile_sensor_data)
            self.pub[(s, "pose")] = self.create_publisher(PoseStamped, f"/rescue/vla/{s}/pose", 10)
        self.pub_sync = self.create_publisher(String, "/rescue/vla/sensor_sync", 10)
        self.create_timer(0.05, self._tick)
        self.get_logger().info("VLA_SENSOR_BRIDGE_READY")

    def _load_reg(self):
        """registration.json: world_from_map {xy_m, yaw_deg}. Yalniz hava pozunu map'e cevirmek icin."""
        f = self.p["registration_json"]
        if not f:
            return None
        try:
            d = json.load(open(f))
            w = d["world_from_map"]
            return {"xy": [float(v) for v in w["xy_m"]], "yaw": math.radians(float(w["yaw_deg"])),
                    "validated": bool(d.get("registration_validated")), "source": d.get("source")}
        except Exception as e:
            self.get_logger().warn(f"registration okunamadi: {e}")
            return None

    def _img(self, s, k, m):
        self.buf[s][k].append(m)

    def _triplet(self, s):
        """Uc goruntunun da geldigi EN YENI ortak an: her RGB icin (yeniden eskiye) termal ve derinlikte
        max_skew_s icindeki en yakin kare aranir; ilk uyan uclu secilir. Henuz gelmemis esler beklenir."""
        r = self.buf[s]
        if not all(r[k] for k in r):
            return None
        lim = float(self.p["max_skew_s"]) * 1e9
        for m in sorted(r["rgb"], key=lambda x: _ns(x.header.stamp), reverse=True):
            t = _ns(m.header.stamp)
            if t <= self.last_out[s]:
                return None
            th = min(r["thermal"], key=lambda x: abs(_ns(x.header.stamp) - t))
            de = min(r["depth"], key=lambda x: abs(_ns(x.header.stamp) - t))
            sk = max(abs(_ns(th.header.stamp) - t), abs(_ns(de.header.stamp) - t))
            if sk <= lim:
                return t, m, th, de, sk
        return None

    def _pose(self, s, t):
        if s == "ground":
            parent, child = self.p["map_frame"], self.p["ground_base_frame"]
        else:
            parent, child = self.p["aerial_world_frame"], self.p["aerial_optical_frame"]
        tr = self.tfb.lookup_transform(parent, child, rclpy.time.Time(nanoseconds=t),
                                       rclpy.duration.Duration(seconds=float(self.p["tf_timeout_s"])))
        x, y, z = tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z
        q = tr.transform.rotation
        out = {"frame_id": parent, "child_frame_id": child, "xyz": [x, y, z], "quat_xyzw": [q.x, q.y, q.z, q.w],
               "yaw_rad": _yaw(q)}
        if s == "aerial":
            out["world_xyz"] = [x, y, z]
            if self.reg is None:
                out["map_xyz"] = None
            else:                                   # map = R(-yaw) (world - t)
                dx, dy = x - self.reg["xy"][0], y - self.reg["xy"][1]
                c, sn = math.cos(-self.reg["yaw"]), math.sin(-self.reg["yaw"])
                out["map_xyz"] = [c * dx - sn * dy, sn * dx + c * dy, z]
                out["registration_validated"] = self.reg["validated"]
        return out

    def _tick(self):
        for s in ("ground", "aerial"):
            b = self._triplet(s)
            if b is None:
                continue
            t, rgb, th, de, sk = b
            if (t - self.last_out[s]) < 1e9 / float(self.p["max_rate_hz"]):
                continue
            try:
                pose = self._pose(s, t)
            except Exception:
                self.stats[s]["pose_missing"] += 1
                continue
            self.last_out[s] = t
            self.seq[s] += 1
            for k, m in (("rgb", rgb), ("thermal", th), ("depth", de)):
                o = Image()
                o.header.stamp, o.header.frame_id = rgb.header.stamp, m.header.frame_id
                o.height, o.width, o.encoding, o.is_bigendian, o.step, o.data = \
                    m.height, m.width, m.encoding, m.is_bigendian, m.step, m.data
                self.pub[(s, k)].publish(o)
            ps = PoseStamped()
            ps.header.stamp = rgb.header.stamp
            if s == "ground" or pose.get("map_xyz") is not None:
                ps.header.frame_id = "map"
                xyz = pose["xyz"] if s == "ground" else pose["map_xyz"]
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = xyz
                q = pose["quat_xyzw"]
                ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
                self.pub[(s, "pose")].publish(ps)
            self.stats[s]["bundles"] += 1
            now = self.get_clock().now().nanoseconds
            self.pub_sync.publish(String(data=json.dumps({
                "schema": SCHEMA, "vehicle": s, "seq": self.seq[s], "stamp_ns": t,
                "sensor_stamps_ns": {"rgb": t, "thermal": _ns(th.header.stamp), "depth": _ns(de.header.stamp)},
                "max_skew_ms": round(sk / 1e6, 3), "age_ms": round((now - t) / 1e6, 1),
                "images": {k: {"topic": f"/rescue/vla/{s}/{k}", "encoding": m.encoding, "width": m.width,
                               "height": m.height, "source_topic": self.p[f"{s}_{k}"]}
                           for k, m in (("rgb", rgb), ("thermal", th), ("depth", de))},
                "pose": pose, "pose_topic": f"/rescue/vla/{s}/pose",
                "units": {"thermal": "16UC1 santikelvin", "depth": "32FC1 metre"},
                "stats": self.stats[s], "motion_authorized": False})))


def main():
    rclpy.init()
    n = Bridge()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == "__main__":
    main()
