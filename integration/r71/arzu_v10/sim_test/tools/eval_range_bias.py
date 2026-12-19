#!/usr/bin/env python3
"""Sahra istegi (17.12.2026): kara mesafe olcumunde sistematik fazla (+0.11-0.18 m) var mi? Derinlikten mesafede ofset?

V7 ham kayitlari (raw_v7; gercek kamera pozu ve gercek GOVDE MERKEZI bilinir) uzerinde, takipcinin tek kare RGB+termal+
derinlik gozlemi icin robot merkezi (base) cercevesinde:
  range_est   = |merkez_tahmini_xy|          (takipcinin range'i ile ayni referans: robot merkezi -> govde merkezi)
  range_true  = |gercek_govde_merkezi_xy|
  surface_rng = gorunen yuzey noktasinin robot merkezine uzakligi
  radyal hata = range_est - range_true (+ = fazla olcum), yanal hata (isina dik)
Ayrica merkez kaydirmasinin katkisi: (center - surface) isin boyunca. Gercek konumlar yalniz bu olcumde kullanilir.
  python eval_range_bias.py --raw ../raw_v7 --out ../../reports/RANGE_BIAS_SAHRA.json [--max-stop 3.0]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RT = HERE.parents[1]
sys.path.insert(0, str(RT))
sys.path.insert(0, str(HERE))
import evaluate as ev                                     # noqa: E402
from victim_tracker import TrackedGroundRuntime           # noqa: E402
from eval_range_v7 import _base_xy                        # noqa: E402


def stats(a):
    a = np.asarray(a, float)
    if not len(a):
        return None
    return {"n": int(len(a)), "median": round(float(np.median(a)), 3), "mean": round(float(a.mean()), 3),
            "p10": round(float(np.percentile(a, 10)), 3), "p90": round(float(np.percentile(a, 90)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-stop", type=float, default=3.0)
    a = ap.parse_args()
    trt = TrackedGroundRuntime(str(RT / "tracking_config.json"))
    T_bc = trt.tracker.loc.T_base_cam
    rows = []
    for run in sorted(p for p in Path(a.raw).iterdir() if p.is_dir() and not p.name.startswith("AERIAL")
                      and (p / "scenario.json").exists()):
        gt = json.loads((run / "ground_truth.json").read_text())
        gtf = {f["index"]: f for f in gt["frames"]}
        tgt = gt["target_victim"]
        tv = next(v for v in gt["victims"] if v["id"] == tgt)
        seen = set()
        for f in (json.loads(l) for l in open(run / "frames.jsonl")):
            if f.get("stop_distance_m") is None or f["stop_distance_m"] > a.max_stop:
                continue
            arr = np.load(run / f["file"])
            h = hashlib.blake2b(b"".join(np.ascontiguousarray(arr[k]).tobytes() for k in ("rgb", "thermal", "depth")),
                                digest_size=16).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            out = trt.rt.infer("ground", f["stamp_ns"], rgb=arr["rgb"], thermal=arr["thermal"], depth=arr["depth"],
                               sensor_stamps_ns=f["sensor_stamps_ns"], profile=trt.profile)
            D = arr["depth"].astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            fr = gtf[f["index"]]
            vis = ev.gt_visibility(arr["thermal"], D, fr, gt["victims"])
            gb = _base_xy(tv["center"][:2], fr["chassis_xy_yaw"])
            rt = float(np.linalg.norm(gb))
            u = gb / rt
            for ob in trt.tracker.ver.observations(out, arr["thermal"], D):
                if not (ob.rgb and ob.thermal and ob.depth_ok and (ob.geom is None or ob.geom["plausible"])):
                    continue
                if ev.box_match(tuple(ob.bbox), vis) != tgt:
                    continue
                cb = (T_bc[:3, :3] @ ob.center_c + T_bc[:3, 3])[:2]
                sb = (T_bc[:3, :3] @ ob.surface_c + T_bc[:3, 3])[:2]
                e = cb - gb
                cx = 0.5 * (ob.bbox[0] + ob.bbox[2])
                ang = math.degrees(math.atan2(abs(cx - trt.tracker.loc.cx), trt.tracker.loc.fx))
                rows.append({"run": run.name, "view": gt["view"], "pose": tgt.split("_")[-1],
                             "stop_m": f["stop_distance_m"], "range_true": rt,
                             "range_est": float(np.linalg.norm(cb)), "surface_range": float(np.linalg.norm(sb)),
                             "radial_err": float(e @ u), "lateral_err": float(e[0] * -u[1] + e[1] * u[0]),
                             "center_shift_along_ray": float((cb - sb) @ u),
                             "true_center_behind_surface": float(rt - float(np.linalg.norm(sb))),
                             "image_angle_deg": ang})
        print(run.name, len(rows), flush=True)

    def grp(sel):
        return {"radial_err_m": stats([r["radial_err"] for r in sel]),
                "range_est_minus_true_m": stats([r["range_est"] - r["range_true"] for r in sel]),
                "lateral_err_m": stats([r["lateral_err"] for r in sel]),
                "model_center_shift_along_ray_m": stats([r["center_shift_along_ray"] for r in sel]),
                "true_center_behind_visible_surface_m": stats([r["true_center_behind_surface"] for r in sel])}
    res = {"note": __doc__.strip().splitlines()[0], "all": grp(rows),
           "by_stop": {str(s): grp([r for r in rows if r["stop_m"] == s]) for s in sorted({r["stop_m"] for r in rows})},
           "by_pose": {p: grp([r for r in rows if r["pose"] == p]) for p in sorted({r["pose"] for r in rows})},
           "by_view": {v: grp([r for r in rows if r["view"] == v]) for v in sorted({r["view"] for r in rows})},
           "by_image_angle": {k: grp([r for r in rows if lo <= r["image_angle_deg"] < hi])
                              for k, (lo, hi) in {"<20": (0, 20), "20-30": (20, 30), "30-40": (30, 40),
                                                  ">=40": (40, 90)}.items()}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["all"], indent=1))


if __name__ == "__main__":
    main()
