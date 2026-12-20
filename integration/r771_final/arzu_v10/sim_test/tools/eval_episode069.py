#!/usr/bin/env python3
"""V5: episode_069 tekrari (S71 dunyasi, E rotasi) - V4 ve V5 ciktilarinin kare kare karsilastirmasi.

Kayit: robot S71 dogma noktasinda (dunya -12.77, -1.19, yaw 90 derece) yerinde saat yonunde ~85 derece doner (episode_069
ile ayni hareket; dunya ayni aile, ancak Sevde kaydindaki run_09 varyanti degil). Her karede: RGB adaylari (kutu, guven,
kenara uzaklik), hedefler, hedef acmayan gozlemlerin nedenleri. Gercek poz yalnizca kenar kutusunun dunya konumunu
bulmak icin kullanilir.

  python eval_episode069.py --run ../raw/S71_E_victims --v4 ../../../perception_runtime_v4 --out ../../reports/V5_EPISODE069_S71.json
"""
import argparse
import importlib
import json
import sys
from pathlib import Path


def run_with(rt_dir, run):
    for m in [k for k in list(sys.modules) if k in ("perception_runtime", "victim_tracker", "multimodal_verifier",
                                                     "victim_localizer", "target_tracker", "npcompat", "edge_pipeline")]:
        del sys.modules[m]
    sys.path.insert(0, str(rt_dir))
    try:
        prt = importlib.import_module("perception_runtime")
        tt = importlib.import_module("target_tracker")
        trt = tt.TrackedGroundRuntime(Path(rt_dir) / "tracking_config.json")
        frames = [json.loads(l) for l in open(run / "frames.jsonl")]
        odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
        oi, rows = 0, []
        for m in frames:
            s = m["stamp_ns"]
            while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
                o = odo[oi]
                trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
                oi += 1
            rgb, th, d = prt.load_npz_triplet(run / m["file"])
            out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
            W = out["image_hw"][1]
            rows.append({"stamp_ns": s,
                         "rgb_candidates": [{"bbox": [round(v, 1) for v in c["bbox_xyxy"]], "conf": c["confidence"],
                                             "status": c["status"],
                                             "edge_dist_px": round(min(c["bbox_xyxy"][0], W - 1 - c["bbox_xyxy"][2]), 1)}
                                            for c in out["candidates"]],
                         "targets": [{"id": t["target_id"], "state": t["state"], "observed": t["observed_this_frame"],
                                      "bbox": (t["image"] or {}).get("bbox_uv"),
                                      "range_m": (t["distance"] or {}).get("range_to_center_m"),
                                      "odom_xyz": t["position"]["estimated_center"]["odom"]["xyz_m"]}
                                     for t in out["targets"]],
                         "untracked": [{"reason": u["reason"], "bbox": u["bbox_uv"], "range_m": u.get("range_m")}
                                       for u in out["untracked_observations"]]})
        return rows
    finally:
        sys.path.remove(str(rt_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--v4", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    v5 = Path(__file__).resolve().parents[2]
    gt = json.load(open(run / "ground_truth.json"))
    res = {"run": run.name, "note": __doc__.strip().splitlines()[0]}
    for tag, d in (("V4", Path(a.v4).resolve()), ("V5", v5)):
        rows = run_with(d, run)
        tg = {}
        for r in rows:
            for t in r["targets"]:
                tg.setdefault(t["id"], set()).add(t["state"])
        res[tag] = {"frames": len(rows),
                    "frames_with_rgb_candidate": sum(1 for r in rows if r["rgb_candidates"]),
                    "frames_with_edge_rgb_candidate_16px": sum(1 for r in rows if any(c["edge_dist_px"] <= 16
                                                                                       for c in r["rgb_candidates"])),
                    "targets": {k: sorted(v) for k, v in tg.items()},
                    "confirmed_targets": sum(1 for v in tg.values() if "MULTI_OBSERVATION_CONFIRMED" in v),
                    "untracked_reasons": {},
                    "frames": rows}
        for r in rows:
            for u in r["untracked"]:
                res[tag]["untracked_reasons"][u["reason"]] = res[tag]["untracked_reasons"].get(u["reason"], 0) + 1
        print(tag, {k: v for k, v in res[tag].items() if k != "frames"})
    res["world_victims"] = [v["id"] for v in gt["victims"]]
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
