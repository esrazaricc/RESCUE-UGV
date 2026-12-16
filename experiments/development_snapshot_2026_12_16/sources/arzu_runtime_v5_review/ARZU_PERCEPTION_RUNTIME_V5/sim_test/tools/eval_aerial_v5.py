#!/usr/bin/env python3
"""V5 IHA degerlendirmesi: 640 tek basina / 320 tek basina / 320 tarama + 640 dogrulama ve map konum hatasi.

Veri: Arzu_V4_Teslim/dataset_hava_v4 'test' bolumu (egitimde kullanilmadi): Sevde dunyasi normal + karanlik ve
egitimde hic kullanilmamis dunyaD_sahra_esra_B2. Kazazedeli ve kazazedesiz (12 bos kare) sahneler.
Gercek kutular (manifest) ve sahnedeki insanlarin gercek dunya merkezleri (data/raw/*/scenes.jsonl) YALNIZCA
olcum icindir. Aday = priority 1 (RGB+termal eslesmis, derinlik denetimi gecmis) aday.
  TP: aday merkezi bir gercek kutunun 5 px genisletilmis icinde (birebir); FP: digerleri; FN: eslesmeyen kutu.
Map hatasi: TP adayinin position_map_m XY'si ile o kisinin gercek dunya merkezi (scenes.jsonl 'center') arasi;
95% yaricap kapsami = hatanin horizontal_95_radius_m icinde kalma orani.

  python eval_aerial_v5.py --data <Arzu_V4_Teslim> --out ../../reports/V5_AERIAL_CASCADE.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import perception_runtime as prt  # noqa: E402
from aerial_cascade import AerialCascade, _runtime  # noqa: E402


def match(cands, boxes, pad=5):
    used, tp, fp = set(), [], []
    for c in cands:
        cx, cy = (c["bbox_xyxy"][0] + c["bbox_xyxy"][2]) / 2, (c["bbox_xyxy"][1] + c["bbox_xyxy"][3]) / 2
        hit = None
        for j, b in enumerate(boxes):
            x0, y0, x1, y1 = b["bbox"]
            if j not in used and x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
                hit = j
                break
        if hit is None:
            fp.append(c)
        else:
            used.add(hit)
            tp.append((c, boxes[hit]))
    return tp, fp, len(boxes) - len(used)


def summarize(rows, key):
    tp = sum(r[key]["tp"] for r in rows)
    fp = sum(r[key]["fp"] for r in rows)
    fn = sum(r[key]["fn"] for r in rows)
    lat = [r[key]["ms"] for r in rows]
    empty = [r for r in rows if r["n_gt"] == 0]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "fp_on_empty_frames": sum(r[key]["fp"] for r in empty), "empty_frames": len(empty),
            "latency_ms_mean": round(float(np.mean(lat)), 2), "latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = Path(a.data)
    man = [m for m in json.load(open(data / "dataset_hava_v4/manifest.json")) if m["split"] == "test"]
    scenes = {}
    for f in (data / "data/raw").glob("*/scenes.jsonl"):
        for line in open(f):
            s = json.loads(line)
            scenes[s["scene"]] = s
    cas = AerialCascade(ROOT / "aerial_cascade_config.json")
    lc = cas.cfg["localization"]
    st = lc["static_tf_map_from_optical"]
    cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    default_pol = cas.cfg["verify_policy"]
    POLS = ("supported_thermal", "rgb_thermal_matched", "rgb_detection", "any_scan_candidate")
    rows, errs, cover, stages = [], [], [], {}
    for k, m in enumerate(man):
        img = data / "dataset_hava_v4" / "test_yeni" / "images" / Path(m["file"]).name   # 'test' bolumunun klasoru
        base = img.parent.parent
        rgb = prt.load_rgb_png(img)
        th = prt.load_thermal_png_centikelvin(base / "thermal" / img.name)
        d = prt.load_depth_png_mm_as_m(base / "depth" / img.name)
        s = (k + 1) * 1_000_000_000
        ss = {"rgb": s, "thermal": s, "depth": s}
        gt = m["boxes"]
        row = {"id": m["id"], "world": m["world"], "light": m["light"], "n_gt": len(gt)}
        for key, rt in (("only_640", cas.verify), ("only_320", cas.scan)):
            t0 = time.perf_counter()
            o = rt.infer("aerial", s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
            ms = (time.perf_counter() - t0) * 1000
            tp, fp, fn = match([c for c in o["candidates"] if c["priority"] == 1], gt)
            row[key] = {"tp": len(tp), "fp": len(fp), "fn": fn, "ms": ms}
        for pol in POLS:
            cas.cfg["verify_policy"] = pol
            t0 = time.perf_counter()
            o_p = cas.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
            ms = (time.perf_counter() - t0) * 1000
            tp_p, fp_p, fn_p = match([c for c in o_p["candidates"] if c["priority"] == 1], gt)
            row["cascade_" + pol] = {"tp": len(tp_p), "fp": len(fp_p), "fn": fn_p, "ms": ms,
                                     "verify_ran": o_p["cascade"]["verify_ran"]}
            if pol == default_pol:
                o, row["cascade"] = o_p, row["cascade_" + pol]
        cas.cfg["verify_policy"] = default_pol
        acc = [c for c in o["candidates"] if c["priority"] == 1]
        for c in o["candidates"]:
            stages[c["cascade"]["stage"]] = stages.get(c["cascade"]["stage"], 0) + 1
        tp, fp, fn = match(acc, gt)
        sc = scenes.get(m["scene"], {})
        hum = {f'{h["kind"]}#{h["idx"]}': h for h in sc.get("humans", [])}
        for c, b in tp:
            h = hum.get(b["who"])
            pm = c.get("position_map_m")
            if h is None or pm is None:
                continue
            e = math.hypot(pm["xyz_m"][0] - h["center"][0], pm["xyz_m"][1] - h["center"][1])
            e_root = math.hypot(pm["xyz_m"][0] - h["x"], pm["xyz_m"][1] - h["y"])
            errs.append({"id": m["id"], "who": b["who"], "err_center_m": round(e, 3), "err_root_m": round(e_root, 3),
                         "r95_m": pm["horizontal_95_radius_m"], "sigma_xyz_m": pm["sigma_xyz_m"],
                         "range_source": pm["range_source"], "occlusion": h.get("occlusion"),
                         "visible_region": h.get("visible_region")})
            cover.append(e <= pm["horizontal_95_radius_m"])
        rows.append(row)
        print(k, m["id"], {x: (row[x]["tp"], row[x]["fp"], row[x]["fn"]) for x in ("only_640", "only_320", "cascade")},
              flush=True)
    ev = np.array([e["err_center_m"] for e in errs]) if errs else np.array([np.nan])
    res = {"data": "dataset_hava_v4 test (Sevde dunyasi normal+karanlik, dunyaD_sahra_esra_B2)",
           "frames": len(rows), "note": "PC olcumu (Gemstone degil). Gercek kutu/konum yalnizca olcumde.",
           "by_mode": {k: summarize(rows, k) for k in ("only_640", "only_320", "cascade")},
           "by_world": {w: {k: summarize([r for r in rows if r["world"] == w], k)
                            for k in ("only_640", "only_320", "cascade")} for w in sorted({r["world"] for r in rows})},
           "by_light": {w: {k: summarize([r for r in rows if r["light"] == w], k)
                            for k in ("only_640", "only_320", "cascade")} for w in sorted({r["light"] for r in rows})},
           "default_verify_policy": default_pol,
           "by_policy": {p: {**summarize(rows, "cascade_" + p), "verify_640_run_fraction": round(
               sum(r["cascade_" + p]["verify_ran"] for r in rows) / len(rows), 4),
               "verify_640_run_fraction_empty_frames": round(
                   sum(r["cascade_" + p]["verify_ran"] for r in rows if r["n_gt"] == 0)
                   / max(1, sum(1 for r in rows if r["n_gt"] == 0)), 4)} for p in POLS},
           "verify_640_run_fraction": round(sum(r["cascade"]["verify_ran"] for r in rows) / len(rows), 4),
           "cascade_stage_counts": stages,
           "map_error": {"n": len(errs), "median_m": round(float(np.median(ev)), 3),
                         "p90_m": round(float(np.percentile(ev, 90)), 3), "max_m": round(float(ev.max()), 3),
                         "within_95_radius_fraction": round(float(np.mean(cover)), 4) if cover else None,
                         "median_95_radius_m": round(float(np.median([e["r95_m"] for e in errs])), 3) if errs else None,
                         "reference": "sahne insaninin gercek govde merkezi (scenes.jsonl center)"},
           "map_error_list": errs, "frames_detail": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("by_mode", "by_policy", "verify_640_run_fraction", "cascade_stage_counts",
                                          "map_error")},
                     indent=1))


if __name__ == "__main__":
    main()
