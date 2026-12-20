#!/usr/bin/env python3
"""V4 yaklasma (1,8-2 m) degerlendirmesi: P rotalari (her kazazedeye merkeze 2.3 / 1.9 / 1.6 m duruslar).

  python eval_approach.py --runs ../raw/*_P_* --out ../../reports/V4_APPROACH_SIM.json

Gercek poz (ground_truth.json) YALNIZCA burada olcum icin kullanilir; takip girdisi degildir.
Durus: gercek sasi pozunun kareler arasi degisimi < 5 mm ve < 0.2 derece olan, >= 2.5 s suren ardisik kareler.
Her durusun son karesinde, o durusta bakilan kazazedeyle (goruntu eslesmesi, evaluate.box_match) eslesen hedefin
"approach" blogu alinir; gercek mesafe = sasi merkezi -> kazazede gercek merkezi, yatay XY.
Siniflama (bant [1.8, 2.0] m, gercek mesafeye gore):
  TP: gercek bantta ve ARRIVAL_VERIFIED;  FP: gercek bant disinda ve ARRIVAL_VERIFIED;
  FN: gercek bantta ve ARRIVAL_VERIFIED degil;  TN: gercek bant disinda ve ARRIVAL_VERIFIED degil.
Ayrica ikincil olarak "medyan bantta" (ARRIVAL_VERIFIED veya IN_BAND_*) iddiasi ayni sekilde siniflanir.
Hareket sirasindaki (durus disi) her kare/hedef icin ARRIVAL_VERIFIED ve IN_BAND_* iddialari ayrica sayilir.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluate import RT_DIR, box_match, gt_visibility  # noqa: F401  (sys.path ayari evaluate icinde)
from perception_runtime import load_npz_triplet
from target_tracker import TrackedGroundRuntime

BAND = (1.8, 2.0)
STOP_DXY, STOP_DYAW, STOP_MIN_S = 0.005, math.radians(0.2), 2.5


def stops(frames, gtf):
    segs, cur = [], [0]
    for i in range(1, len(frames)):
        a, b = gtf[frames[i - 1]["stamp_ns"]]["chassis_xy_yaw"], gtf[frames[i]["stamp_ns"]]["chassis_xy_yaw"]
        dyaw = abs((b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi)
        if math.hypot(b[0] - a[0], b[1] - a[1]) < STOP_DXY and dyaw < STOP_DYAW:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)
    return [s for s in segs if (frames[s[-1]]["stamp_ns"] - frames[s[0]]["stamp_ns"]) / 1e9 >= STOP_MIN_S]


def cls(truth, claim):
    return ("TP" if claim else "FN") if truth else ("FP" if claim else "TN")


def run_one(run, cfg):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    gtf = {f["stamp_ns"]: f for f in gt["frames"]}
    victims = gt["victims"]
    st = stops(frames, gtf)
    stop_of = {i: k for k, s in enumerate(st) for i in s}
    stop_end = {s[-1]: k for k, s in enumerate(st)}
    trt = TrackedGroundRuntime(cfg)
    oi = 0
    assign = {}                     # target -> {victim/None: n}
    moving = {"frames": 0, "arrival_verified_claims": 0, "in_band_claims": 0, "examples": []}
    rows = []
    for i, m in enumerate(frames):
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        fr = gtf[s]
        D = d.astype(np.float64)
        D[~np.isfinite(D) | (D <= 0)] = np.nan
        vis = gt_visibility(th, D, fr, victims)
        for t in out["targets"]:
            if t["observed_this_frame"] and t["image"] is not None:
                vm = box_match(tuple(t["image"]["bbox_uv"]), vis)
                assign.setdefault(t["target_id"], {}).setdefault(vm, 0)
                assign[t["target_id"]][vm] += 1
        cx, cy, _ = fr["chassis_xy_yaw"]
        if i not in stop_of:
            moving["frames"] += 1
            for t in out["targets"]:
                a = t.get("approach") or {}
                if a.get("status") == "ARRIVAL_VERIFIED":
                    moving["arrival_verified_claims"] += 1
                if a.get("status", "").startswith("IN_BAND") or a.get("status") == "ARRIVAL_VERIFIED":
                    moving["in_band_claims"] += 1
                    if len(moving["examples"]) < 5:
                        moving["examples"].append({"frame": i, "target_id": t["target_id"], "status": a["status"]})
        if i in stop_end:
            k = stop_end[i]
            vgt = min(victims, key=lambda v: math.hypot(v["center"][0] - cx, v["center"][1] - cy))
            gd = math.hypot(vgt["center"][0] - cx, vgt["center"][1] - cy)
            tids = [t for t in out["targets"]
                    if max(assign.get(t["target_id"], {None: 1}).items(), key=lambda kv: kv[1])[0] == vgt["id"]]
            t = max(tids, key=lambda t: t["observations"]["total_observation_count"]) if tids else None
            a = (t or {}).get("approach") or {}
            cd = a.get("center_distance_horizontal_m") or {}
            truth = BAND[0] <= gd <= BAND[1]
            claim = a.get("status") == "ARRIVAL_VERIFIED"
            claim2 = claim or str(a.get("status", "")).startswith("IN_BAND")
            rows.append({"stop": k, "frames": len(st[k]), "duration_s": round((frames[st[k][-1]]["stamp_ns"]
                                                                              - frames[st[k][0]]["stamp_ns"]) / 1e9, 2),
                         "victim": vgt["id"], "gt_center_distance_h_m": round(gd, 3), "gt_in_band": truth,
                         "target_id": t["target_id"] if t else None, "targets_matched_to_victim": len(tids),
                         "status": a.get("status"), "criteria": a.get("criteria"), "window": a.get("window"),
                         "est_median_m": cd.get("median"), "sigma_total_m": cd.get("sigma_total_m"),
                         "interval_m": cd.get("interval_m"), "est_median_uncorrected_m": cd.get("median_uncorrected", cd.get("median")),
                         "est_error_m": round(cd["median"] - gd, 3) if cd.get("median") is not None else None,
                         "nearest_surface_median_m": (a.get("nearest_surface_distance_horizontal_m") or {}).get("median"),
                         "class_arrival_verified": cls(truth, claim), "class_median_in_band": cls(truth, claim2)})
    return {"run": run.name, "frames": len(frames), "stops": rows, "moving": moving}


def summarize(res):
    rows = [r for x in res for r in x["stops"]]
    c1 = {k: sum(r["class_arrival_verified"] == k for r in rows) for k in ("TP", "FP", "FN", "TN")}
    c2 = {k: sum(r["class_median_in_band"] == k for r in rows) for k in ("TP", "FP", "FN", "TN")}
    err = [abs(r["est_error_m"]) for r in rows if r["est_error_m"] is not None]
    return {"stops": len(rows), "stops_without_matched_target": sum(r["target_id"] is None for r in rows),
            "arrival_verified": c1, "median_in_band": c2,
            "abs_center_distance_error_m": {"n": len(err), "median": round(float(np.median(err)), 3) if err else None,
                                            "max": round(float(np.max(err)), 3) if err else None},
            "moving_frames": sum(x["moving"]["frames"] for x in res),
            "moving_arrival_verified_claims": sum(x["moving"]["arrival_verified_claims"] for x in res),
            "moving_in_band_claims": sum(x["moving"]["in_band_claims"] for x in res)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default=str(RT_DIR / "tracking_config.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for r in a.runs:
        x = run_one(Path(r), a.config)
        print(json.dumps({"run": x["run"], "stops": [(s["victim"], s["gt_center_distance_h_m"], s["status"],
                                                      s["est_median_m"], s["sigma_total_m"]) for s in x["stops"]],
                          "moving": {k: v for k, v in x["moving"].items() if k != "examples"}}), flush=True)
        res.append(x)
    rep = {"config": a.config, "band_m": list(BAND), "summary": summarize(res), "runs": res,
           "note": "Gercek poz yalnizca degerlendirmede kullanildi. Esikler bu kayitlara gore ayarlanmadi."}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep["summary"]))


if __name__ == "__main__":
    main()
