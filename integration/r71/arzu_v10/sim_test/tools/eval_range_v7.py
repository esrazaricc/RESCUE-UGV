#!/usr/bin/env python3
"""V7 madde 1: mesafeye bagli algilama basarisi ve RGB / termal / derinlik katkisi (tek kare, takip yok).

  python eval_range_v7.py --raw ../raw_v7 --out ../../reports/V7_RANGE.json --csv ../../reports/V7_RANGE_FRAMES.csv
Kareler: her kosuda ICERIGI FARKLI kareler (duran robotun bit bit ayni tekrarlari bir kez sayilir). Durus mesafesi =
robot merkezi -> hedef kazazede merkezi yatay mesafe (8 / 6 / 5 / 4 / 3 / 2 / 1.8 m); donus kareleri ve pencerenin
ilk karesi.
Gercek gorunurluk (evaluate.gt_visibility, V3'ten beri ayni): insan bandindaki gecerli derinlikli pikseller gercek
kamera pozuyla dunyaya tasinir; kazazede govdesine yakin olanlar o kazazedeye aittir; >= 12 piksel = gorunur.
Kanallar (her biri tek kare, ayni runtime / esikler; YOLO 0.50):
  rgb        : YOLO kutusu (kara modeli v4_kara_320, conf >= 0.50)
  thermal    : 300-318 K bolgesi (>= 12 piksel), RGB ve derinlik kullanmadan
  thermal_depth : termal bolge + gecerli derinlik (THERMAL_DEPTH_HYPOTHESIS)
  rgb_thermal   : RGB kutusu + kutuda termal destek (RGB_THERMAL_CANDIDATE)
  fused      : RGB + termal + derinlik gozlemi, insan geometrisine uygun (takipcinin hedef acabilecegi gozlem)
Eslesme: tespit kutusu (+3 px) icinde bir kazazedenin gorunur piksellerinden >= 5 tane (evaluate.box_match).
recall   = hedef kazazede gorunur iken o kanalin onu buldugu kare orani (durus mesafesine gore)
precision= kazazedeyle eslesen tespit / tum tespitler (o durus karelerinde; diger kazazedelerle eslesen YP degildir)
Derinlik katkisi: fused gozlemin konumlanabilme orani ve tek kare merkez hatasi (robot merkezi cercevesi, gercek poz).
Gercek konumlar yalnizca bu degerlendirmede kullanilir.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RT = HERE.parent.parent
sys.path.insert(0, str(RT))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from victim_tracker import TrackedGroundRuntime  # noqa: E402

CH = ("rgb", "thermal", "thermal_depth", "rgb_thermal", "fused")
DISTS = (1.8, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
RELIABLE = {"min_recall": 0.90, "min_precision": 0.90}


def _base_xy(world_xy, chassis):
    x, y, th = chassis
    dx, dy = world_xy[0] - x, world_xy[1] - y
    return np.array([math.cos(th) * dx + math.sin(th) * dy, -math.sin(th) * dx + math.cos(th) * dy])


def detections(trt, out, T, D):
    """Kanal -> [(bbox_xyxy_dahil, ek bilgi)]"""
    res = {k: [] for k in CH}
    for c in out["candidates"]:
        b = c["bbox_xyxy"]
        bb = (int(math.floor(b[0])), int(math.floor(b[1])), int(math.ceil(b[2])) - 1, int(math.ceil(b[3])) - 1)
        res["rgb"].append((bb, None))
        if c["status"] == "RGB_THERMAL_CANDIDATE":
            res["rgb_thermal"].append((bb, None))
    for h in out.get("thermal_hypotheses") or []:
        if h["warm_pixels"] < 12:
            continue
        res["thermal"].append((tuple(h["bbox_uv"]), None))
        if h["status"] == "THERMAL_DEPTH_HYPOTHESIS":
            res["thermal_depth"].append((tuple(h["bbox_uv"]), None))
    obs = trt.tracker.ver.observations(out, T, D) if D is not None else []
    for ob in obs:
        if ob.rgb and ob.thermal and ob.depth_ok and (ob.geom is None or ob.geom["plausible"]):
            cb = trt.tracker.loc.T_base_cam[:3, :3] @ ob.center_c + trt.tracker.loc.T_base_cam[:3, 3]
            res["fused"].append((tuple(ob.bbox), {"center_base": cb[:2]}))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    trt = TrackedGroundRuntime(str(RT / "tracking_config.json"))
    rows = []
    for run in sorted(p for p in Path(a.raw).iterdir() if p.is_dir() and not p.name.startswith("AERIAL")
                      and (p / "scenario.json").exists()):
        gt = json.loads((run / "ground_truth.json").read_text())
        frames = [json.loads(l) for l in open(run / "frames.jsonl")]
        gtf = {f["index"]: f for f in gt["frames"]}
        tgt = gt["target_victim"]
        victims = gt["victims"]
        seen = set()
        for f in frames:
            arr = np.load(run / f["file"])
            h = hashlib.blake2b(b"".join(np.ascontiguousarray(arr[k]).tobytes() for k in ("rgb", "thermal", "depth")),
                                digest_size=16).hexdigest()
            if h in seen:
                continue                                  # duran robotun ayni karesi: bir kez sayilir
            seen.add(h)
            rgb, th, dep = arr["rgb"], arr["thermal"], arr["depth"]
            out = trt.rt.infer("ground", f["stamp_ns"], rgb=rgb, thermal=th, depth=dep,
                               sensor_stamps_ns=f["sensor_stamps_ns"], profile=trt.profile)
            D = dep.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            fr = gtf[f["index"]]
            vis = ev.gt_visibility(th, D, fr, victims)
            det = detections(trt, out, th, D)
            vt = vis[tgt]
            tv = next(v for v in victims if v["id"] == tgt)
            row = {"run": run.name, "world": gt["world"], "view": gt["view"], "victim": tgt, "frame": f["index"],
                   "segment": f["segment"], "stop_distance_m": f["stop_distance_m"],
                   "target_visible": bool(vt["visible"]), "target_px": int(vt["px"]),
                   "target_range_m": round(vt["range_m"], 3), "target_occluded_gt": bool(vt["occluded"]),
                   "target_edge_gt": bool(vt["edge"])}
            for k in CH:
                hit, tp, fp = False, 0, 0
                errs = []
                for bb, extra in det[k]:
                    m = ev.box_match(bb, vis)
                    if m is None:
                        fp += 1
                    else:
                        tp += 1
                        if m == tgt:
                            hit = True
                            if extra is not None:
                                gb = _base_xy(tv["center"][:2], fr["chassis_xy_yaw"])
                                errs.append(float(np.linalg.norm(extra["center_base"] - gb)))
                row[f"{k}_hit"] = hit
                row[f"{k}_tp_det"] = tp
                row[f"{k}_fp_det"] = fp
                if k == "fused":
                    row["fused_center_err_m"] = round(min(errs), 3) if errs else None
            rows.append(row)
        print(run.name, len([r for r in rows if r["run"] == run.name]), "benzersiz kare", flush=True)

    def summarize(sel):
        out = {}
        vis = [r for r in sel if r["target_visible"]]
        out["frames"] = len(sel)
        out["target_visible_frames"] = len(vis)
        for k in CH:
            rec = sum(r[f"{k}_hit"] for r in vis) / len(vis) if vis else None
            tp = sum(r[f"{k}_tp_det"] for r in sel)
            fp = sum(r[f"{k}_fp_det"] for r in sel)
            prec = tp / (tp + fp) if tp + fp else None
            f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and prec + rec > 0) else None
            out[k] = {"recall": None if rec is None else round(rec, 3), "precision": None if prec is None else round(prec, 3),
                      "f1": None if f1 is None else round(f1, 3), "tp_detections": tp, "fp_detections": fp,
                      "hits": int(sum(r[f"{k}_hit"] for r in vis))}
        hits = [r for r in vis if r["fused_hit"]]
        errs = [r["fused_center_err_m"] for r in hits if r["fused_center_err_m"] is not None]
        out["depth_contribution"] = {
            "fused_localized_fraction_of_rgb_thermal_hits": round(len(hits) / max(1, sum(r["rgb_thermal_hit"] for r in vis)), 3),
            "thermal_regions_with_valid_depth_fraction": round(
                sum(r["thermal_depth_hit"] for r in vis) / max(1, sum(r["thermal_hit"] for r in vis)), 3),
            "fused_center_error_median_m": round(float(np.median(errs)), 3) if errs else None,
            "fused_center_error_p90_m": round(float(np.percentile(errs, 90)), 3) if errs else None,
            "fp_removed_by_depth_geometry": int(sum(r["rgb_thermal_fp_det"] for r in sel) - sum(r["fused_fp_det"] for r in sel))}
        return out

    res = {"note": "Gazebo simulasyonu (W1/W2/D2, yeni yerlesimler). Tek kare; ayni icerikli tekrar kareleri bir kez sayildi.",
           "reliable_rule": RELIABLE, "by_distance": {}, "by_view_distance": {}, "by_world": {}, "overall": summarize(rows)}
    for d in DISTS:
        res["by_distance"][str(d)] = summarize([r for r in rows if r["stop_distance_m"] == d])
    views = sorted({r["view"] for r in rows})
    for vw in views:
        res["by_view_distance"][vw] = {str(d): summarize([r for r in rows if r["view"] == vw and r["stop_distance_m"] == d])
                                       for d in DISTS}
    for w in sorted({r["world"] for r in rows}):
        res["by_world"][w] = summarize([r for r in rows if r["world"] == w])

    def reliable(table):
        best = None
        for d in DISTS:
            s = table[str(d)]["fused"]
            if s["recall"] is None or s["recall"] < RELIABLE["min_recall"] or (
                    s["precision"] is not None and s["precision"] < RELIABLE["min_precision"]):
                break
            best = d
        return best
    res["reliable_detection_distance_m"] = {"all_views": reliable(res["by_distance"]),
                                            **{vw: reliable(res["by_view_distance"][vw]) for vw in views}}
    for k in ("rgb", "thermal", "rgb_thermal"):
        def rel_k(table, k=k):
            best = None
            for d in DISTS:
                s = table[str(d)][k]
                if s["recall"] is None or s["recall"] < RELIABLE["min_recall"] or (
                        s["precision"] is not None and s["precision"] < RELIABLE["min_precision"]):
                    break
                best = d
            return best
        res["reliable_detection_distance_m"][f"channel_{k}_all_views"] = rel_k(res["by_distance"])
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(res["reliable_detection_distance_m"]))
    for d in DISTS:
        s = res["by_distance"][str(d)]
        print(d, s["target_visible_frames"], {k: (s[k]["recall"], s[k]["precision"]) for k in CH},
              s["depth_contribution"]["fused_center_error_median_m"])


if __name__ == "__main__":
    main()
