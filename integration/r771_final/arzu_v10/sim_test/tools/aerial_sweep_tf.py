#!/usr/bin/env python3
"""V9.1 test yardimcisi: HAREKETLI hava kamerasi benzetimi (gercek sistemde IHA rotasi + otopilot TF'i).

Gazebo'daki aerial_recon modelini sim saatine gore sabit hizla serit (lawnmower) rotasinda tasir (gz set_pose) ve her
tasimada world -> aerial_recon/sensor_link/aerial_rgb_optical TF'ini AYNI sim zaman damgasiyla yayinlar. Algilama
dugumu TF'i karenin zaman damgasinda arar (V9.1), bu yuzden kamera hareket halindeyken de dogru poz kullanilir.
GT kullanmaz. Bitince 'SWEEP_DONE' yazar.
  python3 aerial_sweep_tf.py --world rescue_disaster_30x30_v4 --lanes="-16,-6,16,-6;16,-3,-16,-3" --alt 15 --speed 1.0
"""
import argparse
import math
import subprocess
import time

import rclpy
import rclpy.time
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import TransformBroadcaster

Q_DOWN = (0.7071067811865476, -0.7071067811865476, 0.0, 0.0)     # world <- optik (asagi bakis), aerial_record.py ile ayni
Q_MODEL = (0.0, 0.7071067811865476, 0.0, 0.7071067811865476)     # model pozu rpy(0, pi/2, 0) (SDF ile ayni)


def path_points(lanes):
    pts = []
    for ln in lanes:
        x0, y0, x1, y1 = map(float, ln.split(","))
        pts += [(x0, y0), (x1, y1)]
    return pts


def pos_at(pts, s):
    for a, b in zip(pts, pts[1:]):
        L = math.dist(a, b)
        if s <= L:
            f = s / L if L > 0 else 0.0
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), False
        s -= L
    return pts[-1], True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="rescue_disaster_30x30_v4")
    ap.add_argument("--model", default="aerial_recon")
    ap.add_argument("--lanes", default="-16,-6,16,-6;16,-3,-16,-3", help="x0,y0,x1,y1;... (--lanes=... bicimi)")
    ap.add_argument("--alt", type=float, default=15.0)
    ap.add_argument("--speed", type=float, default=1.0, help="m/s (sim saati)")
    ap.add_argument("--period", type=float, default=1.0, help="tasima periyodu, sim s")
    ap.add_argument("--park", type=float, nargs=3, default=None, help="bitince modeli bu noktaya tasi (x y z)")
    a = ap.parse_args()
    rclpy.init()
    n = Node("v91_aerial_sweep", parameter_overrides=[Parameter("use_sim_time", value=True)])
    br = TransformBroadcaster(n)
    pts = path_points(a.lanes.split(";"))

    def now_s():
        return n.get_clock().now().nanoseconds * 1e-9

    while rclpy.ok() and now_s() == 0.0:
        rclpy.spin_once(n, timeout_sec=0.1)

    prev = {}

    def tf(x, y, z, stamp):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "world"
        t.child_frame_id = "aerial_recon/sensor_link/aerial_rgb_optical"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
        (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z,
         t.transform.rotation.w) = Q_DOWN
        br.sendTransform(t)

    def gz_srv(srv, reqtype, req):
        subprocess.run(["gz", "service", "-s", f"/world/{a.world}/{srv}", "--reqtype", reqtype,
                        "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)

    def place(x, y, z):
        """Benzetimi DURAKLAT -> tasi -> yeni pozu (sim saati donukken) yayinla -> devam. Kamera pozunun degistigi
        an sim saatinde tek bir noktadir; kare zaman damgasina gore TF aramasi belirsiz kalmaz."""
        rclpy.spin_once(n, timeout_sec=0.0)
        if prev:
            tf(*prev["xyz"], n.get_clock().now().to_msg())
        gz_srv("control", "gz.msgs.WorldControl", "pause: true")
        time.sleep(0.2)
        rclpy.spin_once(n, timeout_sec=0.05)
        tp = n.get_clock().now().nanoseconds
        if prev:
            tf(*prev["xyz"], rclpy.time.Time(nanoseconds=tp).to_msg())
        req = (f'name: "{a.model}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{x: {Q_MODEL[0]}, y: {Q_MODEL[1]}, z: {Q_MODEL[2]}, w: {Q_MODEL[3]}}}')
        gz_srv("set_pose", "gz.msgs.Pose", req)
        tf(x, y, z, rclpy.time.Time(nanoseconds=tp + 1_000_000).to_msg())
        prev["xyz"] = (x, y, z)
        gz_srv("control", "gz.msgs.WorldControl", "pause: false")

    t0 = now_s()
    last = -1e9
    n_moves = 0
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.02)
        s = now_s()
        if s - last < a.period:
            if prev:                                         # hareketler arasinda guncel pozu surekli yayinla
                tf(*prev["xyz"], n.get_clock().now().to_msg())
            continue
        (x, y), done = pos_at(pts, (s - t0) * a.speed)
        place(x, y, a.alt)
        last = s
        n_moves += 1
        if done:
            break
    print(f"SWEEP_DONE moves={n_moves} sim_s={now_s() - t0:.1f}", flush=True)
    if a.park:
        place(*a.park)
    # son pozu bir sure daha yayinla (son karelerin TF'i bulunabilsin)
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.05)
        if prev:
            tf(*prev["xyz"], n.get_clock().now().to_msg())
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
