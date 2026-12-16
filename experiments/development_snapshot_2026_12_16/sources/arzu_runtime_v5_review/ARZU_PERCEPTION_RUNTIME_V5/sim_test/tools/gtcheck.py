#!/usr/bin/env python3
"""Kayit sonrasi hizli denetim: her kazazede kac karede gorunur (gercek poz ile), kategori sayilari."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import gt_visibility  # noqa: E402

for r in sys.argv[1:]:
    run = Path(r)
    gt = json.load(open(run / "ground_truth.json"))
    gtf = {f["stamp_ns"]: f for f in gt["frames"]}
    cnt = {v["id"]: {"vis": 0, "far": 0, "edge": 0, "occ": 0, "maxpx": 0, "ranges": []} for v in gt["victims"]}
    n = 0
    for l in open(run / "frames.jsonl"):
        m = json.loads(l)
        z = np.load(run / m["file"])
        D = z["depth"].astype(np.float64)
        D[~np.isfinite(D) | (D <= 0)] = np.nan
        vis = gt_visibility(z["thermal"], D, gtf[m["stamp_ns"]], gt["victims"])
        n += 1
        for vid, x in vis.items():
            c = cnt[vid]
            if x["visible"]:
                c["vis"] += 1
                c["far"] += x["far"]
                c["edge"] += x["edge"]
                c["occ"] += x["occluded"]
                c["ranges"].append(round(x["range_m"], 1))
            c["maxpx"] = max(c["maxpx"], x["px"])
    print(run.name, "frames", n)
    for vid, c in cnt.items():
        rg = c.pop("ranges")
        print("  ", vid, c, "range", (min(rg), max(rg)) if rg else None)
