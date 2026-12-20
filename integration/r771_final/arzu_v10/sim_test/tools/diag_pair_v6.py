#!/usr/bin/env python3
"""Tani: yakin cift kazazedeler (W1 pair_a, S71 pair_b) gorunurken her karede RGB kutulari, termal bolgeler ve
gozlemler. Gercek poz/gorunurluk yalnizca tani icindir."""
import json
import sys
from pathlib import Path

import numpy as np

from evaluate import gt_visibility, RT_DIR  # noqa: F401
import geom3
from perception_runtime import PerceptionRuntime, load_npz_triplet
from victim_tracker import load_tracking_config, GroundTargetTracker

run = Path(sys.argv[1])
ids = sys.argv[2].split(",")
p, cfg = load_tracking_config(RT_DIR / "tracking_config.json")
rt = PerceptionRuntime(p.parent / cfg["runtime_config"], sources=("ground",))
tr = GroundTargetTracker(cfg)
frames = [json.loads(l) for l in open(run / "frames.jsonl")]
gt = json.load(open(run / "ground_truth.json"))
gtf = {f["stamp_ns"]: f for f in gt["frames"]}
vic = gt["victims"]
n = 0
for m in frames:
    rgb, th, d = load_npz_triplet(run / m["file"])
    D = d.astype(np.float64)
    D[~np.isfinite(D) | (D <= 0)] = np.nan
    fr = gtf[m["stamp_ns"]]
    vis = gt_visibility(th, D, fr, vic)
    if not all(vis[i]["visible"] for i in ids) or fr["chassis_xy_yaw"][0] < float(sys.argv[4] if len(sys.argv) > 4 else -99):
        continue
    out = rt.infer("ground", m["stamp_ns"], rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
    D32 = d.astype(np.float32, copy=True)
    D32[~np.isfinite(D32) | (D32 <= 0)] = np.nan
    obs = tr.ver.observations(out, th, D32)
    gtb = {i: [int(v) for v in vis[i]["bbox"]] if vis[i].get("bbox") else None for i in ids}
    hy = [(h["bbox_uv"], h["status"], h.get("warm_pixels")) for h in out["thermal_hypotheses"] or []]
    ob = []
    for o in obs:
        w = geom3.cam_to_world(o.center_c[None], fr["camera_xyz"], fr["camera_rpy"])[0] if o.depth_ok else None
        ob.append({"bbox": o.bbox, "rgb": o.rgb, "split": o.split_from if isinstance(o.split_from, str) else None,
                   "hyps": len(o.hyp_ids), "world": None if w is None else [round(w[0], 2), round(w[1], 2)]})
    print(round(m["stamp_ns"] / 1e9 - 1000, 1), "GT", gtb, "\n   RGB", [([round(v) for v in c["bbox_xyxy"]],
          round(c["confidence"], 2)) for c in out["candidates"]], "\n   HYP", hy, "\n   OBS", ob)
    n += 1
    if n >= int(sys.argv[3] if len(sys.argv) > 3 else 12):
        break
print("centers", {v["id"]: [round(c, 2) for c in v["center"][:2]] for v in vic if v["id"] in ids})
