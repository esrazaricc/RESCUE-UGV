#!/usr/bin/env python3
"""Tani (gelistirme kumesi): dogrulanan yanlis pozitif hedeflerin dogrulandigi andaki boyut/durus kaniti."""
import json
import sys
from collections import Counter
from pathlib import Path

from evaluate import RT_DIR, nearest_object, odom_to_world  # noqa: F401
from perception_runtime import load_npz_triplet
from target_tracker import TrackedGroundRuntime

for run in map(Path, sys.argv[1:]):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    origin = gt["odom_origin_world_xy_yaw"]
    trt = TrackedGroundRuntime(RT_DIR / "tracking_config.json")
    oi, seen, kinds = 0, set(), {}
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        for t in out["targets"]:
            if t["observed_this_frame"] and t["image"] is not None:
                k = kinds.setdefault(t["target_id"], Counter())
                k[(t["image"]["split"], t["image"]["edge_guard"], t["image"]["occlusion_suspected"],
                   t["image"]["full_view_size_check"])] += 1
            if t["state"] == "MULTI_OBSERVATION_CONFIRMED" and t["target_id"] not in seen:
                seen.add(t["target_id"])
                pw = odom_to_world(t["position"]["estimated_center"]["odom"]["xyz_m"], origin)
                src = nearest_object(pw, gt)
                if any(src == f"victim:{v['id']}" for v in gt["victims"]) or not src.startswith("like"):
                    near_victim = min(((pw[0] - v["center"][0]) ** 2 + (pw[1] - v["center"][1]) ** 2) ** 0.5
                                      for v in gt["victims"]) if gt["victims"] else 99
                    if near_victim < 1.0:
                        continue
                tr = trt.tracker.tracks[t["target_id"]]
                print(run.name, t["target_id"], src, "size", t["size_check"], "merged", t["identity"]["merged_ids"],
                      "obs", dict(kinds.get(t["target_id"], {})), "geom", t["image"]["geometry"], flush=True)
