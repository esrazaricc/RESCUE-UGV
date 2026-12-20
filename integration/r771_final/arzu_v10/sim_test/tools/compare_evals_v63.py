#!/usr/bin/env python3
"""V6.2 / V6.3 simulasyon degerlendirmelerini yan yana ozetler. Kullanim: python compare_evals.py <v63_eval dizini> <cikti.json>"""
import json
import sys
from pathlib import Path

O = Path(sys.argv[1])
TRACK = ["TEST_TRACKING", "TEST_A_TRACKING", "DEV_HOT_W1W2", "DEV_D2", "DEV_S71_V5RUNS", "DEV_V3_WORLDS"]
ARR = ["TEST_ARRIVAL", "CAL_ARRIVAL"]
CEN = ["CENTER_TEST", "CENTER_CAL"]


def r3(x):
    return None if x is None else round(float(x), 3)


def track_sum(runs):
    s = {"runs": len(runs), "targets": 0, "tp_targets": 0, "fp_targets": 0, "fp_confirmed": 0,
         "victims_visible": 0, "victims_detected": 0, "victims_confirmed": 0, "id_switches": 0, "victim_ids": 0,
         "pos_err_median_by_run": [], "within95_by_run": [], "map_target_level_median_by_run": [],
         "map_target_level_within95_by_run": []}
    for r in runs:
        v3 = r["v3"]
        s["targets"] += v3["targets_total"]; s["tp_targets"] += v3["tp_targets"]; s["fp_targets"] += v3["fp_targets"]
        s["fp_confirmed"] += v3["fp_confirmed_targets"]
        pe = v3.get("position_error_m") or {}
        s["pos_err_median_by_run"].append(r3(pe.get("median")))
        s["within95_by_run"].append(r3(v3.get("error_within_reported_95_radius")))
        tl = ((v3.get("map_position_error_m") or {}).get("target_level") or {})
        s["map_target_level_median_by_run"].append(r3(tl.get("median")))
        s["map_target_level_within95_by_run"].append(r3(tl.get("within_reported_95_radius")))
        for vid, v in r["victims"].items():
            if not v.get("visible_frames"):
                continue
            s["victims_visible"] += 1
            s["victims_detected"] += bool(v.get("v3_detected"))
            s["victims_confirmed"] += bool(v.get("v3_confirmed"))
            s["id_switches"] += v.get("id_switches", 0)
            s["victim_ids"] += len(v.get("v3_target_ids") or [])
    return s


res = {}
for name in TRACK:
    a, b = O / f"v6_2_{name}.json", O / f"v6_3_{name}.json"
    if a.exists() and b.exists():
        res[name] = {"V6.2": track_sum(json.load(open(a))), "V6.3": track_sum(json.load(open(b)))}
for name in ARR:
    a, b = O / f"v6_2_{name}.json", O / f"v6_3_{name}.json"
    if a.exists() and b.exists():
        res[name] = {"V6.2": json.load(open(a))["summary"], "V6.3": json.load(open(b))["summary"]}
for name in CEN:
    a, b = O / f"v6_2_{name}.json", O / f"v6_3_{name}.json"
    if a.exists() and b.exists():
        da, db = json.load(open(a)), json.load(open(b))
        res[name] = {"V6.2": {"all": da["all"], "near": da["near_1.5_2.5_m_not_edge"]},
                     "V6.3": {"all": db["all"], "near": db["near_1.5_2.5_m_not_edge"]},
                     "rows_identical": da["rows"] == db["rows"]}
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, ensure_ascii=False))
for k, v in res.items():
    print("==", k)
    if "rows_identical" in v:
        print("  kare bazli satirlar ayni:", v["rows_identical"])
        continue
    for ver in ("V6.2", "V6.3"):
        print(" ", ver, json.dumps(v[ver], ensure_ascii=False)[:900])
