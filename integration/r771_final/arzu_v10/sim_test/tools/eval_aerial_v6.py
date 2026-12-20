#!/usr/bin/env python3
"""V6 IHA karsilastirmasi: yalniz 320, yalniz 640, V5 kademesi (V5 kodu), V6 kademesi (dogrulama onbellegi).

Iki test kumesi:
  frames : Arzu_V4_Teslim/dataset_hava_v4 'test' bolumu (133 bagimsiz kare; Sevde dunyasi normal + karanlik,
           egitimde kullanilmamis dunyaD_sahra_esra_B2; 12 kazazedesiz). Eslestirme: kutu (V5 ile ayni kural).
  seq    : V6 IHA dizisi (sim_test/raw/AERIAL_S71_*; S71 dunyasi, 15 m, bekleme + serit tarama + geri donus).
           Eslestirme: adayin map konumu ile gercek kazazede merkezi <= 1.0 m (birebir).
Kabul edilen tespit: yalniz 320 / 640 / V5 kademesi -> priority 1 aday; V6 -> cascade.consumable = true.
Her yontem ayri surecte calisir (RSS tepe degeri = o yontemin RAM kullanimi). PC olcumu (Gemstone degil).

  python eval_aerial_v6.py --data <Arzu_V4_Teslim> --seq ../raw/AERIAL_S71_H_victims ../raw/AERIAL_S71_H_novictim \\
      --v5 ../../../perception_runtime_v5 --out ../../reports/V6_AERIAL_COMPARISON.json
"""
import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODES = ("only_320", "only_640", "v5_cascade", "v6_cascade")


def match_box(cands, boxes, pad=5):
    used, tp, fp = set(), 0, 0
    for c in cands:
        cx, cy = (c["bbox_xyxy"][0] + c["bbox_xyxy"][2]) / 2, (c["bbox_xyxy"][1] + c["bbox_xyxy"][3]) / 2
        hit = None
        for j, b in enumerate(boxes):
            x0, y0, x1, y1 = b["bbox"]
            if j not in used and x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
                hit = j
                break
        if hit is None:
            fp += 1
        else:
            used.add(hit)
            tp += 1
    return tp, fp, len(boxes) - len(used)


def match_map(pts, gts, gate=1.0):
    used, tp, fp = set(), 0, 0
    for p in pts:
        best, bd = None, gate
        for j, g in enumerate(gts):
            d = math.hypot(p[0] - g[0], p[1] - g[1])
            if j not in used and d <= bd:
                best, bd = j, d
        if best is None:
            fp += 1
        else:
            used.add(best)
            tp += 1
    return tp, fp, len(gts) - len(used)


def in_view(centers, tf, lc, margin_px=10):
    """Gercek kazazede merkezi bu karenin goruntusune dusuyor mu (kamera pozu + ic parametreler)."""
    from victim_localizer import quat_to_matrix
    R = quat_to_matrix(tf["quat_xyzw"])
    t = np.asarray(tf["xyz"], float)
    fx, fy, cx, cy = lc["intrinsics_fx_fy_cx_cy"]
    out = []
    for c in centers:
        pc = R.T @ (np.asarray(c, float) - t)
        if pc[2] <= 0:
            continue
        u, v = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
        if margin_px <= u < 640 - margin_px and margin_px <= v < 640 - margin_px:
            out.append([float(c[0]), float(c[1])])
    return out


def worker(a):
    """Tek yontem, tek surec."""
    rtdir = Path(a.v5).resolve() if a.mode == "v5_cascade" else ROOT
    sys.path.insert(0, str(rtdir))
    import perception_runtime as prt
    import aerial_cascade as ac
    cfgp = rtdir / "aerial_cascade_config.json"
    if a.mode == "v6_cascade":
        cas = ac.AerialCascadeV6(cfgp)
    else:
        cas = ac.AerialCascade(cfgp)
    if a.mode == "v5_cascade":
        cas.cfg["verify_policy"] = "supported_thermal"
    loc6 = None
    if a.mode != "v6_cascade":                    # ortak konum hesabi (eslestirme icin): V6 lokalizasyonu
        sys.path.insert(0, str(ROOT))
    lc = cas.cfg["localization"]
    rows, lat, ver = [], [], 0
    if a.set == "frames":
        data = Path(a.data)
        man = [m for m in json.load(open(data / "dataset_hava_v4/manifest.json")) if m["split"] == "test"]
        def gen_frames():
            for m in man:
                img = data / "dataset_hava_v4" / "test_yeni" / "images" / Path(m["file"]).name
                base = img.parent.parent
                yield (prt.load_rgb_png(img), prt.load_thermal_png_centikelvin(base / "thermal" / img.name),
                       prt.load_depth_png_mm_as_m(base / "depth" / img.name), m["boxes"], None)
        items = gen_frames()          # kareler tek tek okunur (RSS = yontemin kendi bellek kullanimi)
        st = lc["static_tf_map_from_optical"]
        cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    else:
        def gen_seq():
            for run in a.seq:
                run = Path(run)
                gt = json.load(open(run / "ground_truth.json"))
                g = [v["center"] for v in gt["victims"]]
                for l in open(run / "frames.jsonl"):
                    m = json.loads(l)
                    z = np.load(run / m["file"])
                    tf = m["tf_map_from_optical"]
                    yield (z["rgb"], z["thermal"], z["depth"], in_view(g, tf, lc), tf)
                yield None                        # kayit siniri: onbellek sifirlanir
        items = gen_seq()
    k = 0
    for it in items:
        if it is None:
            if a.mode == "v6_cascade":
                cas.cache = []
            continue
        rgb, th, d, gtb, tf = it
        s = 1_000_000_000_000 + k * 1_000_000_000
        k += 1
        ss = {"rgb": s, "thermal": s, "depth": s}
        if tf is not None:
            cas.loc.add_transform(s, lc["map_frame_id"], lc["camera_optical_frame_id"], tf["xyz"], tf["quat_xyzw"])
        t0 = time.perf_counter()
        if a.mode == "only_320":
            o = cas.scan.infer("aerial", s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
        elif a.mode == "only_640":
            o = cas.verify.infer("aerial", s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
        else:
            o = cas.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
        ms = (time.perf_counter() - t0) * 1000
        lat.append(ms)
        if a.mode == "v6_cascade":
            acc = [c for c in o["candidates"] if c["cascade"].get("consumable")]
            ver += int(o["cascade"]["verify_ran"])
        else:
            acc = [c for c in o["candidates"] if c["priority"] == 1]
            if a.mode == "v5_cascade":
                ver += int(o["cascade"]["verify_ran"])
            elif a.mode == "only_640":
                ver += 1
        if a.set == "frames":
            tp, fp, fn = match_box(acc, gtb)
            n_gt = len(gtb)
        else:
            Dm = d.astype(np.float32, copy=True)
            Dm[~np.isfinite(Dm) | (Dm <= 0)] = np.nan
            pts = []
            for c in acc:
                pos = c.get("position_map_m")
                if pos is None:
                    pos, _ = cas._locate(c, s, Dm, th) if "T" in cas._locate.__code__.co_varnames else cas._locate(c, s, Dm)
                if pos is not None:
                    pts.append(pos["xyz_m"][:2])
            tp, fp, fn = match_map(pts, gtb)
            n_gt = len(gtb)
        rows.append({"tp": tp, "fp": fp, "fn": fn, "ms": ms, "n_gt": n_gt})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    json.dump({"rows": rows, "verify_runs": ver, "rss_peak_mb": rss}, open(a.out, "w"))


def summarize(r):
    rows = r["rows"]
    tp, fp, fn = (sum(x[k] for x in rows) for k in ("tp", "fp", "fn"))
    p = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    lat = [x["ms"] for x in rows]
    empty = [x for x in rows if x["n_gt"] == 0]
    return {"frames": len(rows), "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(rc, 4),
            "f1": round(2 * p * rc / max(p + rc, 1e-9), 4), "fp_on_empty_frames": sum(x["fp"] for x in empty),
            "empty_frames": len(empty), "verify_640_run_fraction": round(r["verify_runs"] / max(len(rows), 1), 4),
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "latency_ms_mean": round(float(np.mean(lat)), 2), "rss_peak_mb": round(r["rss_peak_mb"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--seq", nargs="*", default=[])
    ap.add_argument("--v5", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mode")
    ap.add_argument("--set")
    a = ap.parse_args()
    if a.mode:
        return worker(a)
    res = {"note": __doc__.strip().splitlines()[0], "pc_measurement_not_gemstone": True, "sets": {}}
    sets = []
    if a.data:
        sets.append("frames")
    if a.seq:
        sets.append("seq")
    for st in sets:
        res["sets"][st] = {}
        for m in MODES:
            part = Path(f"/tmp/aer_{st}_{m}.json")
            cmd = [sys.executable, __file__, "--mode", m, "--set", st, "--v5", a.v5, "--out", str(part)]
            if a.data:
                cmd += ["--data", a.data]
            if a.seq:
                cmd += ["--seq", *a.seq]
            subprocess.run(cmd, check=True)
            res["sets"][st][m] = summarize(json.load(open(part)))
            print(st, m, json.dumps(res["sets"][st][m]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
