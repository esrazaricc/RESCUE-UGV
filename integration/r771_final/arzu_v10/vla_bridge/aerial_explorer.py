#!/usr/bin/env python3
"""V10 hava araci kesif dugumu (SIMULASYON: gercek sistemde IHA otopilotu + rota planlayici bu dugumun yerini alir).

Surekli calisir. Hava kamerasinin pozunu (world -> aerial_recon/sensor_link/aerial_rgb_optical) her an yayinlar; EXPLORE
komutu gelince serit (lawnmower) rotasini sim saatine gore ucar, sonra bekleme noktasina doner ve bekler.
Tasima V9.1 aerial_sweep_tf.py ile ayni: benzetim duraklatilir -> model tasinir -> yeni poz ayni damgayla yayinlanir.
Kazazede konumu kullanmaz, SDF okumaz.

  in : /rescue/vla/aerial_cmd  std_msgs/String {"cmd":"EXPLORE","lanes":"x0,y0,x1,y1;...","alt":15,"speed":1.0}
                                               {"cmd":"HOLD"} (rotayi keser, bekleme noktasina doner)
  out: /rescue/vla/aerial_status std_msgs/String {"state":"HOLDING|EXPLORING","xyz":[..],"progress":0-1,"sweep_id":..}
"""
import argparse
import json
import math
import subprocess
import threading
import time

import rclpy
import rclpy.time
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

Q_DOWN = (0.7071067811865476, -0.7071067811865476, 0.0, 0.0)     # world <- optik (asagi bakis), V9.1 ile ayni
Q_MODEL = (0.0, 0.7071067811865476, 0.0, 0.7071067811865476)


def path_points(lanes):
    pts = []
    for ln in lanes.split(";"):
        x0, y0, x1, y1 = map(float, ln.split(","))
        pts += [(x0, y0), (x1, y1)]
    return pts


def pos_at(pts, s):
    total = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    for a, b in zip(pts, pts[1:]):
        L = math.dist(a, b)
        if s <= L:
            f = s / L if L > 0 else 0.0
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])), False, total
        s -= L
    return pts[-1], True, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="rescue_disaster_30x30_v4")
    ap.add_argument("--model", default="aerial_recon")
    ap.add_argument("--home", type=float, nargs=3, default=[0.0, 0.0, 30.0], help="bekleme noktasi (world, m)")
    ap.add_argument("--lanes", default="-16,-6,16,-6;16,-3,-16,-3", help="varsayilan EXPLORE rotasi")
    ap.add_argument("--alt", type=float, default=15.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--period", type=float, default=1.0, help="tasima periyodu (sim s)")
    a = ap.parse_args()
    rclpy.init()
    n = Node("v10_aerial_explorer", parameter_overrides=[Parameter("use_sim_time", value=True)])
    br = TransformBroadcaster(n)
    pub = n.create_publisher(String, "/rescue/vla/aerial_status", 10)
    lock = threading.Lock()
    st = {"state": "HOLDING", "cmd": None, "sweep_id": 0, "progress": None}
    prev = {}

    def on_cmd(m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with lock:
            if d.get("cmd") == "EXPLORE":
                st["cmd"] = {"lanes": d.get("lanes") or a.lanes, "alt": float(d.get("alt") or a.alt),
                             "speed": float(d.get("speed") or a.speed)}
            elif d.get("cmd") == "HOLD":
                st["cmd"] = "HOLD"
    n.create_subscription(String, "/rescue/vla/aerial_cmd", on_cmd, 10)

    def tf(x, y, z, stamp):
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = "world"
        t.child_frame_id = "aerial_recon/sensor_link/aerial_rgb_optical"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = float(x), float(y), float(z)
        (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w) = Q_DOWN
        br.sendTransform(t)

    def gz_srv(srv, reqtype, req):
        subprocess.run(["gz", "service", "-s", f"/world/{a.world}/{srv}", "--reqtype", reqtype,
                        "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)

    def place(x, y, z):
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

    def now_s():
        return n.get_clock().now().nanoseconds * 1e-9

    def status():
        pub.publish(String(data=json.dumps({"state": st["state"], "xyz": list(prev.get("xyz", ())),
                                            "progress": st["progress"], "sweep_id": st["sweep_id"],
                                            "stamp_ns": n.get_clock().now().nanoseconds})))

    while rclpy.ok() and now_s() == 0.0:
        rclpy.spin_once(n, timeout_sec=0.1)
    place(*a.home)
    print("AERIAL_EXPLORER_READY", flush=True)
    sweep, t0, last, last_st = None, 0.0, -1e9, 0.0
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.02)
        with lock:
            cmd, st["cmd"] = st["cmd"], None
        if cmd == "HOLD" and sweep is not None:
            sweep = None
            place(*a.home)
            st.update(state="HOLDING", progress=None)
        elif isinstance(cmd, dict):
            sweep, t0, last = (path_points(cmd["lanes"]), cmd), now_s(), -1e9
            st["sweep_id"] += 1
            st["state"] = "EXPLORING"
        s = now_s()
        if sweep is not None and s - last >= a.period:
            pts, c = sweep
            (x, y), done, total = pos_at(pts, (s - t0) * c["speed"])
            place(x, y, c["alt"])
            last = s
            st["progress"] = round(min(1.0, (s - t0) * c["speed"] / max(total, 1e-6)), 3)
            if done:
                print(f"SWEEP_DONE id={st['sweep_id']}", flush=True)
                sweep = None
                place(*a.home)
                st.update(state="HOLDING")
        elif prev:
            tf(*prev["xyz"], n.get_clock().now().to_msg())
        if time.monotonic() - last_st > 1.0:
            status()
            last_st = time.monotonic()
    n.destroy_node()


if __name__ == "__main__":
    main()
