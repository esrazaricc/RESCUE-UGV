#!/usr/bin/env python3
"""Tani: kazazede ve sicak nesne hedeflerinde tam gorunum boyut olcumleri (V5 boyut kurali neden gecti/gecmedi).
Hedef -> kazazede eslemesi evaluate.py raporundan (v3_target_ids) alinir; gercek konum yalnizca bu eslemede."""
import json
import sys
from pathlib import Path

from evaluate import RT_DIR  # noqa: F401
from perception_runtime import load_npz_triplet
from target_tracker import TrackedGroundRuntime

rep = {r["run"]: r for r in json.load(open(sys.argv[1]))}
out = {}
for run in sys.argv[2:]:
    run = Path(run)
    r = rep[run.name]
    tmap = {}
    for vid, v in r["victims"].items():
        for t in v.get("v3_target_ids") or []:
            tmap[t] = vid
    for f in r["v3"]["fp_target_list"]:
        tmap[f["target_id"]] = "FP:" + (f.get("source") or "?")
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    trt = TrackedGroundRuntime(RT_DIR / "tracking_config.json")
    oi, stat = 0, {}
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        o = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        for t in o["targets"]:
            if not t["observed_this_frame"] or t["image"] is None:
                continue
            im = t["image"]
            st = stat.setdefault(t["target_id"], {"obs": 0, "full_view": 0, "edge_guard": 0, "occl": 0, "extents": []})
            st["obs"] += 1
            if im["full_view_size_check"] is not None:
                st["full_view"] += 1
                st["extents"].append(im["geometry"]["extent_max_m"])
                st.setdefault("areas", []).append(im["geometry"].get("visible_area_m2"))
                st.setdefault("tops", []).append(im["geometry"]["top_height_above_ground_m"])
            st["edge_guard"] += bool(im["edge_guard"])
            st["occl"] += bool(im["occlusion_suspected"])
    res = {}
    for tid, st in stat.items():
        ex = sorted(st["extents"])
        res[tid] = {"label": tmap.get(tid, "?"), "obs": st["obs"], "full_view": st["full_view"],
                    "edge_guard": st["edge_guard"], "occlusion": st["occl"],
                    "full_view_extent_max": max(ex) if ex else None,
                    "full_view_extent_median": ex[len(ex) // 2] if ex else None,
                    "full_view_area_max": max(st.get("areas") or [0]) or None,
                    "full_view_area_median": sorted(st.get("areas") or [0])[len(st.get("areas") or [0]) // 2] or None,
                    "full_view_top_median": sorted(st.get("tops") or [0])[len(st.get("tops") or [0]) // 2] or None}
    out[run.name] = res
    for tid, x in sorted(res.items(), key=lambda kv: kv[1]["label"]):
        print(run.name, tid, x)
json.dump(out, open(sys.argv[-1] if sys.argv[-1].endswith(".json") and len(sys.argv) > 3 else Path(__file__).resolve().parents[2] / "reports/V6_SIZE_DIAG.json", "w"), indent=1)
