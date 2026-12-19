#!/usr/bin/env python3
"""Senaryo rotasini Gazebo'da kaydeder: ham RGB / termal / derinlik + odometri + (ayri dosyada) gercek poz.

  python record.py --world W1 --start A --variant victims   (Gazebo ilgili dunyayla acikken)
Cikti: raw/<W>_<S>_<variant>/
  frames/f_00000.npz        rgb uint8 (240,320,3) RGB sirasi | thermal uint16 centikelvin | depth float32 metre
  frames.jsonl              stamp_ns, sensor_stamps_ns, dosya, simulasyon damgalari
  odometry.jsonl            20 Hz, frame_id rescue_ugv/odom -> child rescue_ugv/chassis (gurultulu tekerlek odometrisi)
  ground_truth.json         YALNIZCA DEGERLENDIRME: sasi/kamera gercek pozlari, kazazedeler, nesneler
  scenario.json             rota komutlari, kinematik denetim, odometri gurultu modeli
Robota hareket komutu verilmez; sensor duzenegi (rig) rota pozlarina tasinir.
"""
import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RESCUE_WORKSPACE", str(Path.home() / "rescue_ugv"))
import traj  # noqa: E402
from rig3 import Rig, lidar_offset, robot_camera_offset, rpy_to_quat, set_pose  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHASSIS_Z = 0.21                       # kalibre dunyada robot pozu z (sasi merkezi)
T0_NS = 1_000_000_000_000              # 1000 s
PARK = (60.0, 60.0, -5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--variant", choices=("victims", "novictim"), required=True)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--suffix", default="", help="kayit adi eki (ornek: lowlight; dusuk isik dunya dosyasiyla)")
    ap.add_argument("--lidar", action="store_true", help="V6: robot lidar'i (gpu_lidar) ile tarama da kaydet (gercek SLAM)")
    a = ap.parse_args()
    sc = SCENARIOS[a.world]
    s = sc["starts"][a.start]
    os.environ["RESCUE_WORLD_NAME"] = sc["world"]
    import scene as scn                # WORLD ortam degiskeninden okunur
    from scene_geom import occluder_poses, victim_gt
    scn.WORLD = sc["world"]
    run = f"{a.world}_{a.start}_{a.variant}" + (f"_{a.suffix}" if a.suffix else "")
    out = ROOT / "raw" / run
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cam_off = robot_camera_offset()
    # --- sahne havuzu (bir kez eklenir; kullanilmayanlar park noktasinda)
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
    placed = {"decoys": [], "likes": [], "occluders": [], "victims": []}
    for idx, x, y, yaw in s["decoys"]:
        n, size, t = pool.put_decoy(idx, x, y, yaw)
        placed["decoys"].append({"name": n, "x": x, "y": y, "yaw": yaw, "size": size, "temperature_k": t})
    for kind, x, y, yaw in s["likes"]:
        pool.put_like(kind, x, y, yaw)
        temp = scn.LIKE_OBJECTS[kind][2] if len(scn.LIKE_OBJECTS[kind]) > 2 else None
        placed["likes"].append({"kind": kind, "x": x, "y": y, "yaw": yaw, "temperature_k": temp})
    for v in s["victims"]:              # ortuculer iki varyantta da yerinde (enkaz)
        for kind, idx, px, py, pz, yaw, tilt, sz in occluder_poses(v):
            if kind == "block":
                n, _ = pool.put_block(idx, px, py, yaw)
            else:
                n, _ = pool.put_occluder(idx, px, py, pz, yaw, tilt)
            placed["occluders"].append({"name": n, "type": kind, "x": px, "y": py, "z": pz, "yaw": yaw, "tilt": tilt,
                                        "size": sz, "for_victim": v["id"]})
    gt_victims = []
    if a.variant == "victims":
        for v in s["victims"]:
            pool.put_human(v["kind"], 0, v["x"], v["y"], v["yaw"], v["pose"])
            gt_victims.append(victim_gt(v))
        for wv in sc["world_victims"]:
            set_pose(sc["world"], wv["model"], *wv["pose"])
            gt_victims.append({"id": wv["id"], "kind": "world_model", "center": wv["center"],
                               "foot": [wv["center"][0] - wv["axis"][0] * wv["length_m"] / 2,
                                        wv["center"][1] - wv["axis"][1] * wv["length_m"] / 2],
                               "head": [wv["center"][0] + wv["axis"][0] * wv["length_m"] / 2,
                                        wv["center"][1] + wv["axis"][1] * wv["length_m"] / 2],
                               "length_m": wv["length_m"], "height_m": 2 * wv["center"][2], "occluders": []})
    else:
        for wv in sc["world_victims"]:
            set_pose(sc["world"], wv["model"], *PARK)
    time.sleep(1.0)
    # --- rota, odometri
    tr = traj.generate(s["start"], s["cmds"])
    lim = traj.check_limits(tr)
    if not lim["ok"]:
        raise SystemExit(f"kinematic limits violated {lim}")
    seed = zlib.crc32(f"{a.world}_{a.start}".encode())          # ayni rota -> ayni odometri gurultusu
    odo, noise = traj.simulate_odometry(tr, seed=seed)
    with open(out / "odometry.jsonl", "w") as f:
        for t, x, y, th in odo:
            q = rpy_to_quat(0.0, 0.0, th)
            f.write(json.dumps({"stamp_ns": T0_NS + int(round(t * 1e9)), "frame_id": "rescue_ugv/odom",
                                "child_frame_id": "rescue_ugv/chassis", "xyz": [x, y, 0.0],
                                "quat_xyzw": list(q)}) + "\n")
    rig = Rig(sc["world"], ROOT / "logs", lidar=a.lidar)
    lid_off = lidar_offset()
    times = np.arange(0.0, tr[-1, 0] + 1e-9, a.step)
    frames_meta, gt_frames, fails = [], [], 0
    t_wall = time.time()
    for k, t in enumerate(times):
        x, y, th = traj.pose_at(tr, t)
        cx = x + cam_off[0] * math.cos(th) - cam_off[1] * math.sin(th)
        cy = y + cam_off[0] * math.sin(th) + cam_off[1] * math.cos(th)
        cz = CHASSIS_Z + cam_off[2]
        f = None
        for _ in range(3):
            lp = (x + lid_off[0] * math.cos(th) - lid_off[1] * math.sin(th),
                  y + lid_off[0] * math.sin(th) + lid_off[1] * math.cos(th), CHASSIS_Z + lid_off[2], 0.0, 0.0, th)
            f = rig.grab(cx, cy, cz, 0.0, 0.0, th, lidar_pose=lp if a.lidar else None)
            if f is not None:
                break
        if f is None:
            fails += 1
            print("FAIL", k, rig.reject_reason, flush=True)
            continue
        stamp = T0_NS + int(round(t * 1e9))
        fn = f"frames/f_{k:05d}.npz"
        extra = {"scan": f["scan"]["ranges"]} if f.get("scan") else {}
        np.savez_compressed(out / fn, rgb=f["rgb"], thermal=f["thermal"], depth=f["depth"], **extra)
        frames_meta.append({"index": k, "file": fn, "stamp_ns": stamp,
                            "sensor_stamps_ns": {"rgb": stamp, "thermal": stamp, "depth": stamp},
                            "encodings": {"rgb": f["rgb_encoding"], "thermal": f["thermal_encoding"],
                                          "depth": f["depth_encoding"]},
                            "sim_capture_stamps_s": f["sim_stamps_s"],
                            "scan": None if not f.get("scan") else {
                                k: float(v) for k, v in f["scan"].items() if k != "ranges"} | {
                                "frame_id": "rescue_ugv/chassis/lidar", "stamp_ns": stamp}})
        gt_frames.append({"index": k, "stamp_ns": stamp, "chassis_xy_yaw": [x, y, th],
                          "camera_xyz": [cx, cy, cz], "camera_rpy": [0.0, 0.0, th]})
        if k % 40 == 0:
            print(run, k, "/", len(times), round(time.time() - t_wall, 1), "s", flush=True)
    rig.close()
    with open(out / "frames.jsonl", "w") as fo:
        for m in frames_meta:
            fo.write(json.dumps(m) + "\n")
    json.dump({"WARNING": "YALNIZCA test/degerlendirme. Algilama ve takip girdisi DEGILDIR.",
               "world": a.world, "world_name": sc["world"], "start": a.start, "variant": a.variant,
               "frames": gt_frames, "victims": gt_victims, "objects": placed,
               "odom_origin_world_xy_yaw": list(s["start"]), "camera_from_chassis_xyz": list(cam_off),
               "chassis_z": CHASSIS_Z}, open(out / "ground_truth.json", "w"), indent=1)
    json.dump({"run": run, "world_file": sc["world_file"] if not a.suffix else sc["world_file"].replace(".sdf", f"_{a.suffix}.sdf"), "purpose": s["purpose"], "start": list(s["start"]),
               "cmds": [list(c) for c in s["cmds"]], "kinematic_check": lim, "frame_step_s": a.step,
               "frames": len(frames_meta), "failed_grabs": fails, "odometry_noise_model": noise,
               "stamp_origin_ns": T0_NS, "sensor_source": "worlds/robot_sensor_source_odom_calib_v1.sdf",
               "lidar": bool(a.lidar), "lidar_from_chassis_xyz": list(lid_off),
               "contract": {"rgb": "uint8 (240,320,3) RGB", "thermal": "uint16 (240,320) centikelvin",
                            "depth": "float32 (240,320) metre, planar z; inf/nan gecersiz"}},
              open(out / "scenario.json", "w"), indent=1)
    print("DONE", run, len(frames_meta), "frames", fails, "fails", round(time.time() - t_wall, 1), "s")


if __name__ == "__main__":
    main()
