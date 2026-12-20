#!/usr/bin/env python3
"""Tani: harita konumu hatasinin buyuk kuyrugu (> 3 m). evaluate.py ile ayni eslestirme (goruntu kutusu -> gercek
kazazede gorunur pikselleri); hedefin konumu ve en yakin gercek nesne yazdirilir. Gercek veriler yalniz tani icindir."""
import json
import math
import sys
from pathlib import Path

import numpy as np

from evaluate import box_match, gt_visibility, nearest_object, odom_to_world, RT_DIR  # noqa: F401
from perception_runtime import load_npz_triplet
from target_tracker import TrackedGroundRuntime

run = Path(sys.argv[1])
frames = [json.loads(l) for l in open(run / "frames.jsonl")]
odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
gt = json.load(open(run / "ground_truth.json"))
gtf = {f["stamp_ns"]: f for f in gt["frames"]}
vic = gt["victims"]
origin = gt["odom_origin_world_xy_yaw"]
trt = TrackedGroundRuntime(RT_DIR / "tracking_config.json")
oi, rows = 0, []
for m in frames:
    s = m["stamp_ns"]
    while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
        o = odo[oi]
        trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
        oi += 1
    rgb, th, d = load_npz_triplet(run / m["file"])
    out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
    D = d.astype(np.float64)
    D[~np.isfinite(D) | (D <= 0)] = np.nan
    fr = gtf[s]
    vis = gt_visibility(th, D, fr, vic)
    for t in out["targets"]:
        if not (t["observed_this_frame"] and t["image"] is not None):
            continue
        vm = box_match(tuple(t["image"]["bbox_uv"]), vis)
        if vm is None:
            continue
        vv = next(v for v in vic if v["id"] == vm)
        pw = odom_to_world(t["position"]["estimated_center"]["odom"]["xyz_m"], origin)
        e = math.hypot(pw[0] - vv["center"][0], pw[1] - vv["center"][1])
        rows.append((e, t["target_id"], vm, [round(pw[0], 2), round(pw[1], 2)], nearest_object(pw, gt),
                     t["image"]["bbox_uv"], t["image"]["kind"], round(s / 1e9 - 1000, 1)))
big = [r for r in rows if r[0] > 3.0]
print("n", len(rows), "big", len(big))
from collections import Counter
print(Counter((r[1], r[2], r[4]) for r in big).most_common(10))
for r in big[:8]:
    print(r)
