#!/usr/bin/env python3
"""evaluate.py sonuclarindan V2 / V3 karsilastirma tablolari (Markdown) ve toplu JSON.

  python summarize.py --results ../../reports/V3_SIM_RESULTS_stride1.json ../../reports/V3_SIM_RESULTS_stride2.json
"""
import argparse
import json

import numpy as np


def agg(res):
    A = {"runs": len(res), "frames": sum(r["frames"] for r in res)}
    vrun = [r for r in res if r["run"].endswith("_victims")]
    nrun = [r for r in res if r["run"].endswith("_novictim")]
    vics = [(r["run"], k, v) for r in vrun for k, v in r["victims"].items() if v["visible_frames"] >= 3]
    A["victims_visible"] = len(vics)
    A["v2_detected"] = sum(v["v2_detected"] for _, _, v in vics)
    A["v3_detected"] = sum(v["v3_detected"] for _, _, v in vics)
    A["v3_confirmed"] = sum(v["v3_confirmed"] for _, _, v in vics)
    A["v2_missed"] = [f"{r}:{k}" for r, k, v in vics if not v["v2_detected"]]
    A["v3_missed"] = [f"{r}:{k}" for r, k, v in vics if not v["v3_detected"]]
    A["v3_not_confirmed"] = [f"{r}:{k}" for r, k, v in vics if not v["v3_confirmed"]]
    A["v3_id_switches"] = sum(v["id_switches"] for _, _, v in vics)
    A["v3_victims_with_multiple_ids"] = sum(len(v["v3_target_ids"]) > 1 for _, _, v in vics)
    A["v3_reid_events"] = sum(v["reid_events"] for _, _, v in vics)
    A["v3_reid_same_id"] = sum(v["reid_same_id"] for _, _, v in vics)
    for nm, rr in (("victim_runs", vrun), ("novictim_runs", nrun)):
        A[f"v2_fp_detections_{nm}"] = sum(r["v2"]["fp_detections"] for r in rr)
        A[f"v2_fp_rgb_thermal_{nm}"] = sum(r["v2"]["fp_rgb_thermal_candidates"] for r in rr)
        A[f"v2_frames_with_fp_{nm}"] = sum(r["v2"]["frames_with_fp"] for r in rr)
        A[f"frames_{nm}"] = sum(r["frames"] for r in rr)
        A[f"v3_fp_targets_{nm}"] = sum(r["v3"]["fp_targets"] for r in rr)
        A[f"v3_fp_confirmed_{nm}"] = sum(r["v3"]["fp_confirmed_targets"] for r in rr)
    src = {}
    for r in res:
        for f in r["v3"]["fp_target_list"]:
            src[f["source"] or "?"] = src.get(f["source"] or "?", 0) + 1
    A["v3_fp_sources"] = src
    v2src = {}
    for r in res:
        for k, n in r["v2"]["fp_by_kind_or_source"].items():
            v2src[k] = v2src.get(k, 0) + n
    A["v2_fp_sources"] = v2src
    pe = sum((r["_pos_err"] for r in res), [])
    pe2 = sum((r["_v2_pos_err"] for r in res), [])
    A["v3_pos_err_m"] = {"n": len(pe), "median": float(np.median(pe)) if pe else None,
                         "p90": float(np.percentile(pe, 90)) if pe else None}
    A["v2_pos_err_m"] = {"n": len(pe2), "median": float(np.median(pe2)) if pe2 else None,
                         "p90": float(np.percentile(pe2, 90)) if pe2 else None}
    cov = [r["v3"]["error_within_reported_95_radius"] for r in res if r["v3"]["error_within_reported_95_radius"] is not None]
    A["v3_err_within_95_radius_mean_over_runs"] = float(np.mean(cov)) if cov else None
    l2 = sum((r["_lat_v2"] for r in res), [])
    l3 = sum((r["_lat_v3"] for r in res), [])
    A["latency_pc_ms"] = {"v2_p50": float(np.percentile(l2, 50)), "v2_p95": float(np.percentile(l2, 95)),
                          "v3_p50": float(np.percentile(l3, 50)), "v3_p95": float(np.percentile(l3, 95)),
                          "tracker_only_p50": float(np.percentile(np.array(l3) - np.array(l2), 50)),
                          "tracker_only_p95": float(np.percentile(np.array(l3) - np.array(l2), 95))}
    cats = {}
    for _, _, v in vics:
        for c, (n, a, b) in v["frames_by_category_[visible,v2_detected,v3_observed]"].items():
            x = cats.setdefault(c, [0, 0, 0])
            x[0] += n
            x[1] += a
            x[2] += b
    A["frames_by_category"] = cats
    A["time_to_detect_s"] = [v["first_visible_to_v3_detect_s"] for _, _, v in vics
                             if v["first_visible_to_v3_detect_s"] is not None]
    A["time_to_confirm_s"] = [v["first_visible_to_confirm_s"] for _, _, v in vics
                              if v["first_visible_to_confirm_s"] is not None]
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for p in a.results:
        res = json.load(open(p))
        out[p.split("/")[-1]] = agg(res)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
