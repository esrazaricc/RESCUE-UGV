#!/usr/bin/env python3
"""V9 uctan uca deney degerlendirmesi. GT (gt_<deney>.json) YALNIZ burada okunur.

  python3 eval_e2e_v9.py reports/live_v9 [-o reports/V9_E2E_EVAL.json]
Olculenler (deney basina):
  hava taramasi : kapsama, GT kazazede basina algilandi mi (1.0 m icinde hava kaydi), yanlis hava kaydi (insan olmayan
                  ya da cift), konum hatasi (map), hata / sigma (belirsizlik kalibrasyonu)
  kimlik        : GT basina kac V-kimligi (tum kayit boyunca konumu GT'ye 1.0 m'den yakin olan), ayni V'nin iki GT'ye
                  baglanmasi (yanlis birlesme), cift kimlik
  R18           : uretilen gorev sayisi, Sahra dogrulayicisi, gorev konumunun GT'ye hatasi
  varis         : gorev basina durum, dogrulanan kimligin GT'si gorevle ayni mi, ilk dogrulama suresi
  World->Map    : calisma zamani tutarlilik ozeti (GT'siz) ve gercek kayit hatasi (GT)
  panel         : result.json, PNG dosyalari, sicaklik alanlari
  guvenlik      : motion_authorized = true kaydi sayisi (tum zarflar)
"""
import argparse
import glob
import gzip
import json
import math
from pathlib import Path

import numpy as np

from r18_task import validate_task

MATCH_M = 1.0          # V7 identity.duplicate_m / TargetManager euclid_limit_m: iki kazazede merkezi arasi ~1 m


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def world_to_map_true(gt, xy):
    t = np.array(gt["true_world_from_map"]["xy_m"], float)
    return _rot(-gt["true_world_from_map"]["yaw_rad"]) @ (np.asarray(xy, float)[:2] - t)


def nearest(gts_map, p):
    d = [(float(np.linalg.norm(np.asarray(p) - g)), k) for k, g in gts_map.items()]
    return min(d) if d else (math.inf, None)


def eval_run(d, exp):
    d = Path(d)
    gt = json.loads((d / f"gt_{exp}.json").read_text())
    gmap = {v["id"]: world_to_map_true(gt, v["center"]) for v in gt["victims"]}
    survey = json.loads((d / f"{exp}_survey.json").read_text())
    tasks = json.loads((d / f"{exp}_r18_tasks.json").read_text())
    cands = json.loads((d / f"{exp}_r18_candidates.json").read_text())
    plan = json.loads((d / f"{exp}_plan.json").read_text())
    wmc = json.loads((d / f"{exp}_world_map_check.json").read_text())
    res = {"exp": exp, "world": gt["world"], "registration_offset_applied": gt["registration_offset_applied"],
           "frames": gt["frames"], "sim_s": gt["sim_s"], "wall_s": gt["wall_s"], "gt_victims": sorted(gmap)}
    # ---------------- hava taramasi
    rows, matched = [], {}
    for r in survey["victims"]:
        dist, g = nearest(gmap, r["map_xy"])
        ok = dist <= MATCH_M
        rows.append({"victim_id": r["victim_id"], "status": r["status"], "gt": g if ok else None,
                     "err_m": round(dist, 3), "sigma_h_m": r["sigma_h_m"], "err_over_sigma": round(dist / r["sigma_h_m"], 2),
                     "aerial_observations": r["aerial_observations"]})
        if ok:
            matched.setdefault(g, []).append(r["victim_id"])
    conf_rows = [x for x in rows if x["status"] == "AERIAL_CONFIRMED"]
    res["aerial_survey"] = {
        "coverage": survey["coverage"],
        "detected_gt": sorted(matched), "missed_gt": sorted(set(gmap) - set(matched)),
        "recall": round(len(matched) / max(1, len(gmap)), 3),
        "confirmed_true": sum(1 for x in conf_rows if x["gt"]), "confirmed_false": sum(1 for x in conf_rows if not x["gt"]),
        "single_obs_records": sum(1 for x in rows if x["status"] != "AERIAL_CONFIRMED"),
        "duplicate_ids_per_gt": {g: v for g, v in matched.items() if len(v) > 1},
        "err_m_confirmed": [x["err_m"] for x in conf_rows if x["gt"]],
        "err_over_sigma_confirmed": [x["err_over_sigma"] for x in conf_rows if x["gt"]],
        "rows": rows}
    # ---------------- R18
    res["r18"] = {"tasks": len(tasks), "sahra_validator_errors": [validate_task(t) for t in tasks if validate_task(t)],
                  "not_sendable": [{"victim_id": c["victim_id"], "reasons": c["reasons"]} for c in cands if not c["sendable"]],
                  "task_err_m": {t["target_id"]: round(nearest(gmap, t["target_xy_map"])[0], 3) for t in tasks},
                  "task_gt": {t["target_id"]: nearest(gmap, t["target_xy_map"])[1] for t in tasks},
                  "uncertainty_m": {t["target_id"]: t["target_uncertainty"] for t in tasks}}
    # ---------------- varis
    arr = []
    for p in plan:
        r = p.get("result") or {}
        gx = r.get("ground_xy_map")
        arr.append({"target_id": p["target_id"], "status": r.get("status", p.get("result")),
                    "first_verified_s": p.get("first_verified"), "route_m": (p.get("viewpoint") or {}).get("route_m"),
                    "task_gt": res["r18"]["task_gt"].get(p["target_id"]),
                    "ground_gt": None if gx is None else nearest(gmap, gx)[1],
                    "ground_err_m": None if gx is None else round(nearest(gmap, gx)[0], 3),
                    "checks": r.get("checks"), "same_victim": r.get("same_victim"),
                    "end_of_stay": p.get("end_of_stay"), "verified_sample_fraction": p.get("verified_sample_fraction"),
                    "samples": [s["status"] for s in p.get("samples", [])]})
    for a in arr:
        a["verified_same_gt"] = bool(a["first_verified_s"] is not None and a["ground_gt"] is not None
                                     and a["ground_gt"] == a["task_gt"])
    res["arrival"] = arr
    res["arrival_summary"] = {"tasks_visited": len(arr), "verified": sum(1 for a in arr if a["first_verified_s"] is not None),
                              "verified_correct_gt": sum(1 for a in arr if a["verified_same_gt"]),
                              "verified_wrong_gt": sum(1 for a in arr if a["first_verified_s"] is not None and not a["verified_same_gt"])}
    # ---------------- kimlik (tum zarflar boyunca)
    v2g, g2v, mot = {}, {}, 0
    n_env = 0
    dup_frames = 0
    for line in gzip.open(d / f"{exp}.jsonl.gz", "rt"):
        e = json.loads(line)
        n_env += 1
        mot += int(e.get("motion_authorized") is True) + sum(int(t.get("motion_authorized") is True) for t in e["targets"])
        seen = {}
        for t in e["targets"]:
            if t["map_xy"] is None or t["position_uncertainty"]["status"] != "OBSERVED":
                continue
            dist, g = nearest(gmap, t["map_xy"])
            if dist <= MATCH_M:
                v2g.setdefault(t["target_id"], set()).add(g)
                g2v.setdefault(g, set()).add(t["target_id"])
                seen.setdefault(g, set()).add(t["target_id"])
        dup_frames += sum(1 for s in seen.values() if len(s) > 1)
    kept = {e["dropped"]: e["kept"] for e in gt["events"] if e.get("event") == "MERGED"}

    def final_id(v):
        seen = set()
        while v in kept and v not in seen:
            seen.add(v)
            v = kept[v]
        return v
    g2v_final = {g: sorted({final_id(v) for v in vs}) for g, vs in g2v.items()}
    v2g_final = {}
    for g, vs in g2v_final.items():
        for v in vs:
            v2g_final.setdefault(v, set()).add(g)
    res["identity"] = {"envelopes": n_env, "ids_per_gt": {g: sorted(v) for g, v in g2v.items()},
                       "ids_per_gt_after_merges": g2v_final,
                       "gt_with_multiple_final_ids": {g: v for g, v in g2v_final.items() if len(v) > 1},
                       "final_ids_bound_to_multiple_gt": {v: sorted(g) for v, g in v2g_final.items() if len(g) > 1},
                       "false_merge_ids": {v: sorted(g) for v, g in v2g.items() if len(g) > 1},
                       "duplicate_id_frames": dup_frames,
                       "secondary_track_events": sum(1 for e in gt["events"] if e.get("event") == "SECONDARY_TRACK_WITHIN_DUPLICATE_M"),
                       "merge_events": [e for e in gt["events"] if e.get("event") in ("MERGED", "MERGE_REFUSED_CANNOT_LINK")]}
    res["motion_authorized_true_records"] = mot
    # ---------------- World->Map
    true_t = np.array(gt["true_world_from_map"]["xy_m"])
    off = gt["registration_offset_applied"]
    res["world_map"] = {"runtime_consistency": wmc["runtime_consistency"], "transform": wmc["transform"],
                        "true_registration_error": {"dxy_m": off[:2], "dyaw_deg": off[2],
                                                    "abs_m": round(math.hypot(off[0], off[1]), 3)}}
    # ---------------- panel
    pr = d / f"{exp}_panel" / "result.json"
    if pr.exists():
        p = json.loads(pr.read_text())
        imgs = [(d / f"{exp}_panel" / f) for v in p["victims"] for f in v["images"].values()]
        res["panel"] = {"victims": p["victim_count"], "images": len(imgs), "images_exist": all(x.exists() for x in imgs),
                        "temperature_c": {v["victim_id"]: (v.get("temperature") or {}).get("human_band_median_c")
                                          for v in p["victims"]},
                        "with_thermal_image": sum(1 for v in p["victims"] if v["images"].get("thermal")),
                        "motion_authorized": p["motion_authorized"]}
    res["perf"] = {k: gt["perf"].get(k) for k in ("ground", "aerial", "model_load_ms", "models_unchanged")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    out = {}
    for g in sorted(glob.glob(str(Path(a.root) / "*" / "gt_*.json"))):
        p = Path(g)
        exp = p.stem[3:]
        key = f"{p.parent.name}/{exp}"
        try:
            out[key] = eval_run(p.parent, exp)
        except FileNotFoundError as e:
            out[key] = {"error": str(e)}
    s = json.dumps(out, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s)
    for k, r in out.items():
        if "error" in r:
            print(k, r["error"])
            continue
        print(k, "| hava recall", r["aerial_survey"]["recall"], "kapsama", r["aerial_survey"]["coverage"]["covered_fraction"],
              "hata", r["aerial_survey"]["err_m_confirmed"], "| gorev", r["r18"]["tasks"],
              "| varis", r["arrival_summary"], "| GT basina son kimlik", r["identity"]["ids_per_gt_after_merges"],
              "| yanlis birlesme", r["identity"]["final_ids_bound_to_multiple_gt"],
              "| WM", r["world_map"]["runtime_consistency"]["status"], "| motion_true", r["motion_authorized_true_records"])


if __name__ == "__main__":
    main()
