#!/usr/bin/env python3
"""V6: gercek slam_toolbox ile map -> odom TF'i uretir (kayit uzerinden, sim saatiyle).

Kayittaki (record.py --lidar) robot lidar taramalari (rescue_ugv/chassis/lidar, 1440 ornek) ve gurultulu tekerlek
odometrisi (rescue_ugv/odom -> rescue_ugv/chassis, 20 Hz) kaydin zaman damgalariyla ROS'a yayinlanir:
  /clock, /tf (odom -> chassis), /tf_static (chassis -> chassis/lidar), /rescue_ugv/scan
slam_toolbox (async, mapping) ekibin parametreleriyle calisir: config/rescue_slam_params.yaml
(SHA-256 ae0e7...; ESRA_CONFIG_FINGERPRINT.json config/rescue_slam_params.yaml ile ayni). slam_toolbox'in /tf'e
yayinladigi map -> rescue_ugv/odom donusumleri zaman damgalariyla <run>/slam_tf.jsonl'e yazilir; slam_toolbox'in
/pose (PoseWithCovarianceStamped) yayini varsa <run>/slam_pose.jsonl'e yazilir.
Gercek poz (Gazebo) bu aracin girdisi DEGILDIR.

  python3 slam_replay.py --run ../raw/S71_H_victims [--rate 1.0] [--domain 42]
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "config" / "rescue_slam_params.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rate", type=float, default=1.0, help="oynatma hizi (sim saniyesi / duvar saniyesi)")
    ap.add_argument("--domain", default="42")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    os.environ["ROS_DOMAIN_ID"] = a.domain
    os.environ["RCUTILS_LOGGING_BUFFERED_STREAM"] = "0"
    import numpy as np
    import rclpy
    from geometry_msgs.msg import TransformStamped, PoseWithCovarianceStamped
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from tf2_msgs.msg import TFMessage

    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    frames = [f for f in frames if f.get("scan")]
    if not frames:
        raise SystemExit("NO_SCANS (record.py --lidar ile kaydedilmeli)")
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    sc = json.load(open(run / "scenario.json"))
    lid = sc.get("lidar_from_chassis_xyz", [0.0, 0.0, 0.12])

    log = open(run / "slam_toolbox.log", "w")
    proc = subprocess.Popen(["ros2", "run", "slam_toolbox", "async_slam_toolbox_node", "--ros-args",
                             "--params-file", str(PARAMS), "-p", "use_sim_time:=true",
                             "-r", "__node:=slam_toolbox"], stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ), start_new_session=True)
    rclpy.init()
    node = rclpy.create_node("v6_slam_replay", parameter_overrides=[])
    qtf = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
    qst = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_clock = node.create_publisher(Clock, "/clock", 10)
    pub_tf = node.create_publisher(TFMessage, "/tf", qtf)
    pub_static = node.create_publisher(TFMessage, "/tf_static", qst)
    pub_scan = node.create_publisher(LaserScan, "/rescue_ugv/scan", 10)
    out_tf, out_pose = [], []

    def on_tf(m):
        for t in m.transforms:
            if t.header.frame_id == "map" and t.child_frame_id == "rescue_ugv/odom":
                s = t.header.stamp.sec * 1_000_000_000 + t.header.stamp.nanosec
                tr, q = t.transform.translation, t.transform.rotation
                out_tf.append({"stamp_ns": s, "frame_id": "map", "child_frame_id": "rescue_ugv/odom",
                               "xyz": [tr.x, tr.y, tr.z], "quat_xyzw": [q.x, q.y, q.z, q.w],
                               "received_clock_ns": clock_ns[0]})

    def on_pose(m):
        s = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        p, q = m.pose.pose.position, m.pose.pose.orientation
        out_pose.append({"stamp_ns": s, "frame_id": m.header.frame_id, "xyz": [p.x, p.y, p.z],
                         "quat_xyzw": [q.x, q.y, q.z, q.w], "covariance": list(m.pose.covariance)})

    node.create_subscription(TFMessage, "/tf", on_tf, qtf)
    node.create_subscription(PoseWithCovarianceStamped, "/pose", on_pose, 10)
    clock_ns = [0]

    def stamp(ns):
        from builtin_interfaces.msg import Time
        return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))

    def tfmsg(ns, parent, child, xyz, q):
        t = TransformStamped()
        t.header.stamp = stamp(ns)
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        return t

    t0 = min(frames[0]["stamp_ns"], odo[0]["stamp_ns"])
    st = TFMessage(transforms=[tfmsg(t0, "rescue_ugv/chassis", "rescue_ugv/chassis/lidar", lid, (0.0, 0.0, 0.0, 1.0))])
    # slam_toolbox (Jazzy) lifecycle dugumudur: ekibin rescue_slam_startup_gate.py'si gibi configure + activate
    from lifecycle_msgs.srv import ChangeState
    from lifecycle_msgs.msg import Transition
    cli = node.create_client(ChangeState, "/slam_toolbox/change_state")
    lifecycle = []
    end = time.monotonic() + 30
    while time.monotonic() < end and not cli.service_is_ready():
        pub_clock.publish(Clock(clock=stamp(t0)))
        rclpy.spin_once(node, timeout_sec=0.1)
    for tid, name in ((Transition.TRANSITION_CONFIGURE, "configure"), (Transition.TRANSITION_ACTIVATE, "activate")):
        fut = cli.call_async(ChangeState.Request(transition=Transition(id=tid)))
        end = time.monotonic() + 30
        while time.monotonic() < end and not fut.done():
            pub_clock.publish(Clock(clock=stamp(t0)))
            pub_static.publish(st)
            rclpy.spin_once(node, timeout_sec=0.05)
        lifecycle.append((name, bool(fut.done() and fut.result() and fut.result().success)))
    if not all(ok for _, ok in lifecycle):
        os.killpg(proc.pid, signal.SIGKILL)
        raise SystemExit(f"SLAM_LIFECYCLE_FAILED {lifecycle}")
    # static TF + saat
    end = time.monotonic() + 3
    while time.monotonic() < end:
        clock_ns[0] = t0
        pub_clock.publish(Clock(clock=stamp(t0)))
        pub_static.publish(st)
        rclpy.spin_once(node, timeout_sec=0.1)
    events = [(o["stamp_ns"], "odom", o) for o in odo] + [(f["stamp_ns"], "scan", f) for f in frames]
    events.sort(key=lambda e: (e[0], e[1] != "odom"))
    wall0, sim0 = time.monotonic(), events[0][0]
    for ns, kind, e in events:
        target = wall0 + (ns - sim0) / 1e9 / a.rate
        while time.monotonic() < target:
            rclpy.spin_once(node, timeout_sec=max(0.0, min(0.01, target - time.monotonic())))
        clock_ns[0] = ns
        pub_clock.publish(Clock(clock=stamp(ns)))
        if kind == "odom":
            pub_tf.publish(TFMessage(transforms=[tfmsg(ns, e["frame_id"], e["child_frame_id"], e["xyz"],
                                                       e["quat_xyzw"])]))
        else:
            z = np.load(run / e["file"])
            r = z["scan"].astype(float)
            m = LaserScan()
            m.header.stamp = stamp(ns)
            m.header.frame_id = "rescue_ugv/chassis/lidar"
            s = e["scan"]
            m.angle_min, m.angle_max, m.angle_increment = s["angle_min"], s["angle_max"], s["angle_increment"]
            m.range_min, m.range_max = s["range_min"], s["range_max"]
            m.time_increment, m.scan_time = 0.0, 0.0
            m.ranges = [float(v) if math.isfinite(v) else float("inf") for v in r]
            pub_scan.publish(m)
        rclpy.spin_once(node, timeout_sec=0.0)
    end = time.monotonic() + 3.0 / a.rate
    while time.monotonic() < end:
        pub_clock.publish(Clock(clock=stamp(clock_ns[0])))
        rclpy.spin_once(node, timeout_sec=0.05)
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    node.destroy_node()
    rclpy.shutdown()
    with open(run / "slam_tf.jsonl", "w") as f:
        for r in out_tf:
            f.write(json.dumps(r) + "\n")
    if out_pose:
        with open(run / "slam_pose.jsonl", "w") as f:
            for r in out_pose:
                f.write(json.dumps(r) + "\n")
    info = {"params": str(PARAMS.relative_to(ROOT)), "scans": len(frames), "odometry": len(odo),
            "map_to_odom_samples": len(out_tf), "pose_samples": len(out_pose), "rate": a.rate, "lifecycle": lifecycle,
            "slam_toolbox_version": subprocess.run(["bash", "-c", "dpkg -s ros-jazzy-slam-toolbox | grep Version"],
                                                   capture_output=True, text=True).stdout.strip()}
    json.dump(info, open(run / "slam_info.json", "w"), indent=1)
    print("SLAM_DONE", json.dumps(info))


if __name__ == "__main__":
    main()
