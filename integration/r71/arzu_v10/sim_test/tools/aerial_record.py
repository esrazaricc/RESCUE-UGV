#!/usr/bin/env python3
"""V6: IHA kare dizisi kaydi (320/640 kademesi ve dogrulama onbellegi testi icin).

Sahra'nin V71 dunyasindaki aerial_recon kamerasinin (640x640, HFOV 60, RGB + termal L16 + derinlik) kopyasi statik bir
model olarak eklenir ve asagi bakarak bir tarama rotasinda (once havada bekleme, sonra serit serit tarama, sonda ayni
bolgeye donus) kareler alinir. Sahne (kazazedeler, sicak nesneler) senaryodan record.py ile ayni sekilde kurulur.
Cikti: raw/AERIAL_<W>_<S>_<variant>/ frames/a_XXXXX.npz (rgb uint8, thermal uint16 cK, depth float32 m),
frames.jsonl (zaman damgasi + map <- optik kamera TF'i), ground_truth.json (YALNIZ degerlendirme: kazazede merkezleri,
sicak nesneler).

  python aerial_record.py --world S71 --start H --variant victims --alt 15
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RESCUE_WORKSPACE", str(Path.home() / "rescue_ugv"))
from rig3 import create, set_pose, to_array  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = Path.home() / "rescue_ugv/v5_inputs/sahra_world_v71/SAHRA_RESCUE_WORLD/worlds/rescue_thermal_world_optimized_v1.sdf"
RIG = "v6_aerial_rig"
TOPICS = {"rgb": f"/{RIG}/rgb", "thermal": f"/{RIG}/thermal", "depth": f"/{RIG}/depth"}
SRCN = {"rgb": "aerial_rgb", "thermal": "aerial_thermal", "depth": "aerial_depth"}
T0_NS = 2_000_000_000_000
Q_DOWN = [0.7071067811865476, -0.7071067811865476, 0.0, 0.0]      # map <- optik (asagi bakis, goruntu yukari = +x)
PARK = (60.0, 60.0, -5.0)


def aerial_sdf(rate=5):
    w = ET.parse(SRC).getroot().find("world")
    m = w.find("model[@name='aerial_recon']")
    sens = {s.get("name"): s for s in m.iter("sensor")}
    model = ET.Element("model", name=RIG)
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="sensor_link")
    for k, n in SRCN.items():
        s = copy.deepcopy(sens[n])
        s.set("name", f"rig_{k}")
        for tag in ("pose", "topic", "update_rate"):
            e = s.find(tag)
            if e is not None:
                s.remove(e)
        ET.SubElement(s, "pose").text = "0 0 0 0 0 0"
        ET.SubElement(s, "topic").text = TOPICS[k]
        ET.SubElement(s, "update_rate").text = str(rate)
        ET.SubElement(s, "always_on").text = "true"
        link.append(s)
    return '<sdf version="1.9">' + ET.tostring(model, encoding="unicode") + "</sdf>"


def path(alt):
    pts = [(-10.0, -8.0)] * 4                                  # havada bekleme (ayni goruntu, onbellek testi)
    for i, y in enumerate((-8.0, 0.0, 8.0)):
        xs = np.arange(-10.0, 10.01, 2.0)
        pts += [(float(x), y) for x in (xs if i % 2 == 0 else xs[::-1])]
    pts += [(float(x), 0.0) for x in np.arange(10.0, -10.01, -4.0)]   # orta seride geri donus (yeniden gorme)
    return [(x, y, alt) for x, y in pts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="S71")
    ap.add_argument("--start", default="H")
    ap.add_argument("--variant", choices=("victims", "novictim"), default="victims")
    ap.add_argument("--alt", type=float, default=15.0)
    a = ap.parse_args()
    sc = SCENARIOS[a.world]
    s = sc["starts"][a.start]
    os.environ["RESCUE_WORLD_NAME"] = sc["world"]
    import scene as scn
    from scene_geom import occluder_poses, victim_gt
    scn.WORLD = sc["world"]
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    import subprocess
    run = f"AERIAL_{a.world}_{a.start}_{a.variant}"
    out = ROOT / "raw" / run
    (out / "frames").mkdir(parents=True, exist_ok=True)
    # --- sahne (record.py ile ayni)
    kinds, likes = {}, set()
    for st in sc["starts"].values():
        for v in st["victims"]:
            kinds[v["kind"]] = 1
        likes |= {k for k, *_ in st["likes"]}
    pool = scn.Scene(kinds, n_occ=2, n_block=2, n_shade=0, n_decoy=3, like_kinds=sorted(likes))
    pool.clear()
    for k, names in pool.humans.items():
        for n in names:
            scn.set_pose(n, *PARK)
    for n, *_ in pool.occ + pool.blocks + pool.decoys:
        scn.set_pose(n, *PARK)
    for n in pool.likes.values():
        scn.set_pose(n, *PARK)
    placed = {"likes": [], "occluders": []}
    for kind, x, y, yaw in s["likes"]:
        pool.put_like(kind, x, y, yaw)
        placed["likes"].append({"kind": kind, "x": x, "y": y, "yaw": yaw})
    for v in s["victims"]:
        for kind, idx, px, py, pz, yaw, tilt, sz in occluder_poses(v):
            if kind == "block":
                pool.put_block(idx, px, py, yaw)
            else:
                pool.put_occluder(idx, px, py, pz, yaw, tilt)
            placed["occluders"].append({"type": kind, "x": px, "y": py, "for_victim": v["id"]})
    gt_victims = []
    if a.variant == "victims":
        for v in s["victims"]:
            pool.put_human(v["kind"], 0, v["x"], v["y"], v["yaw"], v["pose"])
            g = victim_gt(v)
            gt_victims.append({"id": g["id"], "center": g["center"], "occluded": bool(v.get("occluders"))})
        for wv in sc["world_victims"]:
            set_pose(sc["world"], wv["model"], *wv["pose"])
            gt_victims.append({"id": wv["id"], "center": wv["center"], "occluded": False})
    else:
        for wv in sc["world_victims"]:
            set_pose(sc["world"], wv["model"], *PARK)
    time.sleep(1.0)
    # --- hava duzenegi
    rclpy.init()
    node = rclpy.create_node("v6_aerial_capture")
    last, clock = {}, [None]
    for k, t in TOPICS.items():
        node.create_subscription(Image, t, lambda m, key=k: last.__setitem__(key, m), qos_profile_sensor_data)
    node.create_subscription(Clock, "/clock", lambda m: clock.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9), 10)
    tl = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15).stdout
    if TOPICS["rgb"] not in tl:
        ok, msg = create(sc["world"], aerial_sdf(), 0.0, 0.0, a.alt, 0.0, math.pi / 2, 0.0)
        if not ok:
            raise SystemExit("AERIAL_RIG_SPAWN_FAILED " + msg)
    args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in TOPICS.values()] + [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]
    br = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args", "-r",
                           "__node:=bridge_v6_aerial"], stdout=open(ROOT / "logs/bridge_v6_aerial.log", "w"),
                          stderr=subprocess.STDOUT)
    end = time.monotonic() + 60
    while time.monotonic() < end and (len(last) < 3 or clock[0] is None):
        rclpy.spin_once(node, timeout_sec=0.1)
    if len(last) < 3:
        raise SystemExit("AERIAL_NO_FRAMES")
    meta = []
    for k, (x, y, z) in enumerate(path(a.alt)):
        if not set_pose(sc["world"], RIG, x, y, z, 0.0, math.pi / 2, 0.0):
            print("SET_POSE_FAIL", k)
            continue
        t_set = clock[0]
        end = time.monotonic() + 20
        got = None
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
            st = {kk: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for kk, m in last.items()}
            if min(st.values()) >= t_set + 0.3 and max(st.values()) - min(st.values()) <= 0.05:
                got = dict(last)
                break
        if got is None:
            print("TIMEOUT", k)
            continue
        rgb = to_array(got["rgb"], np.uint8, 3)
        th = to_array(got["thermal"], np.uint16)
        d = to_array(got["depth"], np.float32)
        stamp = T0_NS + k * 1_000_000_000
        fn = f"frames/a_{k:05d}.npz"
        np.savez_compressed(out / fn, rgb=rgb, thermal=th, depth=d)
        meta.append({"index": k, "file": fn, "stamp_ns": stamp,
                     "sensor_stamps_ns": {"rgb": stamp, "thermal": stamp, "depth": stamp},
                     "tf_map_from_optical": {"frame_id": "map", "child_frame_id": "aerial_recon/sensor_link/aerial_rgb_optical",
                                             "stamp_ns": stamp, "xyz": [x, y, z], "quat_xyzw": Q_DOWN}})
        if k % 10 == 0:
            print(run, k, flush=True)
    br.terminate()
    node.destroy_node()
    rclpy.shutdown()
    with open(out / "frames.jsonl", "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    json.dump({"WARNING": "YALNIZCA degerlendirme.", "world": a.world, "start": a.start, "variant": a.variant,
               "altitude_m": a.alt, "victims": gt_victims, "objects": placed, "map_equals_world": True},
              open(out / "ground_truth.json", "w"), indent=1)
    print("DONE", run, len(meta), "frames")


if __name__ == "__main__":
    main()
