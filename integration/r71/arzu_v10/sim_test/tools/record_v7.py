#!/usr/bin/env python3
"""V7 kayit: bir dunya + bir gorus (on/arka/yan/ortulu) icin sahneyi kurar, hava karelerini ve her kazazedenin
yaklasma kosusunu (8 -> 1.8 m duruslar, hedefe donus + 2 s gozlem penceresi) kaydeder.

  gz sim -s -r worlds/<W>.sdf &      (ayri)
  python record_v7.py --world W1 --view on
Cikti (sim_test/raw_v7/):
  <W>_<view>_<victim_id>/frames/f_XXXXX.npz   rgb uint8 (240,320,3) | thermal uint16 cK | depth float32 m
  <W>_<view>_<victim_id>/frames.jsonl          stamp_ns, sensor_stamps_ns, stop_distance_m, segment
  <W>_<view>_<victim_id>/odometry.jsonl        20 Hz gurultulu tekerlek odometrisi (record.py ile ayni model)
  <W>_<view>_<victim_id>/ground_truth.json     YALNIZ DEGERLENDIRME
  AERIAL_<W>_<view>/frames/a_XXXXX.npz + frames.jsonl (map <- optik TF) + ground_truth.json
Robota hareket komutu verilmez; sensor duzenegi rota pozlarina tasinir. Duran robotta simulasyon kareleri bit bit
ayni gelir (onceki surumlerde de gozlendi); bu kareler oldugu gibi kaydedilir.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RESCUE_WORKSPACE", str(Path.home() / "rescue_ugv"))
import traj  # noqa: E402
from rig3 import Rig, create, robot_camera_offset, rpy_to_quat, set_pose, to_array  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "raw_v7"
CHASSIS_Z = 0.21
T0_NS = 1_000_000_000_000
PARK = (60.0, 60.0, -5.0)
STEP = 0.2
AERIAL_ALT = 15.0


def segment_times(start, cmds, tags):
    """Etiketli komutlarin [baslangic, bitis] zamanlari (s)."""
    out, t_prev = [], 0.0
    for k in range(len(cmds)):
        t_end = float(traj.generate(start, cmds[:k + 1])[-1, 0])
        if tags[k] is not None:
            out.append((tags[k][0], tags[k][1], t_prev, t_end))
        t_prev = t_end
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--only", default=None, help="yalniz bu kazazede kosusu")
    ap.add_argument("--no-aerial", action="store_true")
    a = ap.parse_args()
    sc = SCENARIOS[a.world]
    os.environ["RESCUE_WORLD_NAME"] = sc["world"]
    import scene as scn
    from scene_geom import victim_gt
    scn.WORLD = sc["world"]
    layout = json.loads((ROOT / "plans/V7_layout.json").read_text())[a.world]
    vics = layout["victims"]
    dis = layout["distractor"]
    # --- sahne: insanlar, iki dikey levha, dikkat dagitici (havuz bir kez eklenir)
    pool = scn.Scene({v["kind"]: 1 for v in vics}, n_occ=0, n_block=0, n_shade=0, n_decoy=0,
                     like_kinds=[dis["kind"]] if dis else [])
    have = scn.existing_models().split()
    walls = []
    for i in range(2):
        n = f"x_v7wall_{i}"
        if n not in have:
            ok, msg = scn._create(scn.occluder_sdf(n, 1.2, 0.6, 0.12), *PARK)
            if not ok:
                raise SystemExit("WALL_SPAWN_FAILED " + msg)
        walls.append(n)
    placed = {"walls": [], "distractor": None}
    gt_victims = []
    for i, v in enumerate(vics):
        vv = v["views"][a.view]
        h = vv["victim"]
        pool.put_human(h["kind"], 0, h["x"], h["y"], h["yaw"], h["pose"])
        g = victim_gt(h)
        g["view"] = a.view
        g["occluded_by_wall"] = vv["wall"] is not None
        gt_victims.append(g)
        if vv["wall"] is not None:
            w = vv["wall"]
            pool._put(walls[i], w["x"], w["y"], w["z"], roll=w["tilt"], yaw=w["yaw"])
            placed["walls"].append({"name": walls[i], "for_victim": v["id"], **w})
        else:
            pool._put(walls[i], *PARK)
    if dis:
        pool.put_like(dis["kind"], dis["x"], dis["y"], dis["yaw"])
        temp = scn.LIKE_OBJECTS[dis["kind"]][2] if len(scn.LIKE_OBJECTS[dis["kind"]]) > 2 else None
        placed["distractor"] = {**dis, "temperature_k": temp}
    for wv in sc["world_victims"]:          # dunyadaki kazazedeler yerinde kalir (GT'ye eklenir)
        set_pose(sc["world"], wv["model"], *wv["pose"])
        gt_victims.append({"id": wv["id"], "kind": "world_model", "center": wv["center"],
                           "foot": [wv["center"][0] - wv["axis"][0] * wv["length_m"] / 2,
                                    wv["center"][1] - wv["axis"][1] * wv["length_m"] / 2],
                           "head": [wv["center"][0] + wv["axis"][0] * wv["length_m"] / 2,
                                    wv["center"][1] + wv["axis"][1] * wv["length_m"] / 2],
                           "length_m": wv["length_m"], "height_m": 2 * wv["center"][2], "occluders": [],
                           "view": None, "occluded_by_wall": False})
    time.sleep(1.0)
    rig = Rig(sc["world"], ROOT / "logs")
    # --- hava kareleri (Sahra V71 aerial_recon kopyasi, 15 m, asagi bakis)
    if not a.no_aerial:
        import aerial_record as ar
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        last = {}
        for k, t in ar.TOPICS.items():
            rig.node.create_subscription(Image, t, lambda m, key=k: last.__setitem__(key, m), qos_profile_sensor_data)
        tl = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15).stdout
        if ar.TOPICS["rgb"] not in tl:
            ok, msg = create(sc["world"], ar.aerial_sdf(), 0.0, 0.0, AERIAL_ALT, 0.0, math.pi / 2, 0.0)
            if not ok:
                raise SystemExit("AERIAL_RIG_SPAWN_FAILED " + msg)
        args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in ar.TOPICS.values()]
        br = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args", "-r",
                               "__node:=bridge_v7_aerial"], stdout=open(ROOT / "logs/bridge_v7_aerial.log", "w"),
                              stderr=subprocess.STDOUT)
        end = time.monotonic() + 60
        while time.monotonic() < end and len(last) < 3:
            rig.rclpy.spin_once(rig.node, timeout_sec=0.1)
        if len(last) < 3:
            raise SystemExit("AERIAL_NO_FRAMES")
        c0, c1 = np.array(vics[0]["center"]), np.array(vics[1]["center"])
        mid = (c0 + c1) / 2
        dv = (c1 - c0) / max(np.linalg.norm(c1 - c0), 1e-6)
        perp = np.array([-dv[1], dv[0]])
        pts = [mid, mid + 3.0 * perp]
        arun = f"AERIAL_{a.world}_{a.view}"
        aout = OUT / arun
        (aout / "frames").mkdir(parents=True, exist_ok=True)
        meta = []
        for k, (x, y) in enumerate(pts):
            got = None
            for _try in range(3):
                if not set_pose(sc["world"], ar.RIG, float(x), float(y), AERIAL_ALT, 0.0, math.pi / 2, 0.0):
                    continue
                rig._drain(0.03)
                t_set = rig.clock_s
                end = time.monotonic() + 20
                while time.monotonic() < end:
                    rig.rclpy.spin_once(rig.node, timeout_sec=0.05)
                    st = {kk: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for kk, m in last.items()}
                    if min(st.values()) >= t_set + 0.3 and max(st.values()) - min(st.values()) <= 0.05:
                        got = dict(last)
                        break
                if got is not None:
                    break
            if got is None:
                print("AERIAL_TIMEOUT", k, flush=True)
                continue
            stamp = 2_000_000_000_000 + k * 1_000_000_000
            fn = f"frames/a_{k:05d}.npz"
            np.savez_compressed(aout / fn, rgb=to_array(got["rgb"], np.uint8, 3), thermal=to_array(got["thermal"], np.uint16),
                                depth=to_array(got["depth"], np.float32))
            meta.append({"index": k, "file": fn, "stamp_ns": stamp,
                         "sensor_stamps_ns": {"rgb": stamp, "thermal": stamp, "depth": stamp},
                         "tf_map_from_optical": {"frame_id": "map",
                                                 "child_frame_id": "aerial_recon/sensor_link/aerial_rgb_optical",
                                                 "stamp_ns": stamp, "xyz": [float(x), float(y), AERIAL_ALT],
                                                 "quat_xyzw": ar.Q_DOWN}})
        set_pose(sc["world"], ar.RIG, *PARK)
        br.terminate()
        with open(aout / "frames.jsonl", "w") as f:
            for m in meta:
                f.write(json.dumps(m) + "\n")
        json.dump({"WARNING": "YALNIZCA degerlendirme.", "world": a.world, "view": a.view, "altitude_m": AERIAL_ALT,
                   "victims": gt_victims, "objects": placed, "map_equals_world": True},
                  open(aout / "ground_truth.json", "w"), indent=1)
        print("DONE", arun, len(meta), "frames", flush=True)
    # --- kara yaklasma kosulari
    cam_off = robot_camera_offset()
    for v in vics:
        if a.only and v["id"] != a.only:
            continue
        run = f"{a.world}_{a.view}_{v['id']}"
        out = OUT / run
        (out / "frames").mkdir(parents=True, exist_ok=True)
        start = tuple(v["start"])
        cmds = [tuple(c) for c in v["cmds"]]
        tags = [None if t is None else tuple(t) for t in v["tags"]]
        tr = traj.generate(start, cmds)
        lim = traj.check_limits(tr)
        if not lim["ok"]:
            raise SystemExit(f"kinematic limits violated {lim}")
        seed = zlib.crc32(f"V7_{a.world}_{v['id']}".encode())
        odo, noise = traj.simulate_odometry(tr, seed=seed)
        with open(out / "odometry.jsonl", "w") as f:
            for t, x, y, th in odo:
                q = rpy_to_quat(0.0, 0.0, th)
                f.write(json.dumps({"stamp_ns": T0_NS + int(round(t * 1e9)), "frame_id": "rescue_ugv/odom",
                                    "child_frame_id": "rescue_ugv/chassis", "xyz": [x, y, 0.0],
                                    "quat_xyzw": list(q)}) + "\n")
        segs = segment_times(start, cmds, tags)
        times = []
        for seg, d, t0, t1 in segs:
            ts = np.arange(t0, t1 + 1e-9, STEP) if seg == "turn_to_target" else np.arange(t0 + STEP, t1 + 1e-9, STEP)
            times += [(float(t), seg, d) for t in ts]
        frames_meta, gt_frames, fails = [], [], 0
        t_wall = time.time()
        for k, (t, seg, d) in enumerate(times):
            x, y, th = traj.pose_at(tr, t)
            cx = x + cam_off[0] * math.cos(th) - cam_off[1] * math.sin(th)
            cy = y + cam_off[0] * math.sin(th) + cam_off[1] * math.cos(th)
            cz = CHASSIS_Z + cam_off[2]
            f = None
            for _ in range(3):
                f = rig.grab(cx, cy, cz, 0.0, 0.0, th)
                if f is not None:
                    break
            if f is None:
                fails += 1
                print("FAIL", k, rig.reject_reason, flush=True)
                continue
            stamp = T0_NS + int(round(t * 1e9))
            fn = f"frames/f_{k:05d}.npz"
            np.savez_compressed(out / fn, rgb=f["rgb"], thermal=f["thermal"], depth=f["depth"])
            frames_meta.append({"index": k, "file": fn, "stamp_ns": stamp,
                                "sensor_stamps_ns": {"rgb": stamp, "thermal": stamp, "depth": stamp},
                                "stop_distance_m": d, "segment": seg, "sim_capture_stamps_s": f["sim_stamps_s"]})
            gt_frames.append({"index": k, "stamp_ns": stamp, "chassis_xy_yaw": [x, y, th],
                              "camera_xyz": [cx, cy, cz], "camera_rpy": [0.0, 0.0, th],
                              "stop_distance_m": d, "segment": seg})
            if k % 40 == 0:
                print(run, k, "/", len(times), round(time.time() - t_wall, 1), "s", flush=True)
        with open(out / "frames.jsonl", "w") as fo:
            for m in frames_meta:
                fo.write(json.dumps(m) + "\n")
        json.dump({"WARNING": "YALNIZCA test/degerlendirme. Algilama ve takip girdisi DEGILDIR.",
                   "world": a.world, "world_name": sc["world"], "view": a.view, "target_victim": v["id"],
                   "frames": gt_frames, "victims": gt_victims, "objects": placed,
                   "odom_origin_world_xy_yaw": list(start), "camera_from_chassis_xyz": list(cam_off),
                   "chassis_z": CHASSIS_Z}, open(out / "ground_truth.json", "w"), indent=1)
        json.dump({"run": run, "world_file": sc["world_file"], "view": a.view, "target_victim": v["id"],
                   "start": list(start), "cmds": [list(c) for c in cmds], "kinematic_check": lim, "frame_step_s": STEP,
                   "frames": len(frames_meta), "failed_grabs": fails, "odometry_noise_model": noise,
                   "stamp_origin_ns": T0_NS, "sensor_source": "worlds/robot_sensor_source_odom_calib_v1.sdf",
                   "segments": [list(s) for s in segs],
                   "contract": {"rgb": "uint8 (240,320,3) RGB", "thermal": "uint16 (240,320) centikelvin",
                                "depth": "float32 (240,320) metre, planar z; inf/nan gecersiz"}},
                  open(out / "scenario.json", "w"), indent=1)
        print("DONE", run, len(frames_meta), "frames", fails, "fails", round(time.time() - t_wall, 1), "s", flush=True)
    rig.close()


if __name__ == "__main__":
    main()
