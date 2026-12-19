#!/usr/bin/env python3
"""V6.1 kalibrasyon denetimi: S71 K1-K9 (her kayitta tek kalibrasyon kazazedesi, 7 durus).

Her karede kara gozlemleri (V6 MultimodalVerifier.observations) uretilir; derinlikli gozlem gercek kamera pozuyla
dunyaya tasinir ve kaydin kalibrasyon kazazedesine (1.5 m icinde) eslenir. Gercek poz/merkez YALNIZCA olcum icindir.
Iki kestirim: sabit (V5 yuzey + center_offset_m) ve V6 durusa gore govde modeli.
Mesafe hatasi = kestirilen merkezin robot merkezine yatay uzakligi - gercek uzaklik.
Bolme kazazede bazindadir (ayni kaydin komsu kareleri ayni tarafta): her poz grubunda bir kazazede disarida
birakilir (LOVO); yanlilik ve sigma kalan iki kazazededen olculur, disaridakinde denetlenir.

  python exp_cal_v61.py --runs raw/S71_K* --out ../../reports/V61_CALIBRATION.json --csv ../../reports/V61_CALIBRATION_ROWS.csv
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np

from evaluate import RT_DIR  # noqa: F401  (sys.path)
import geom3
from perception_runtime import PerceptionRuntime, load_npz_triplet
from victim_tracker import load_tracking_config, GroundTargetTracker

GROUP = {"oturan": "oturan_onden", "yan_sag": "yan_yatan_yandan", "yan_sol": "yan_yatan_yandan",
         "sirtustu": "yatan_bas_tarafindan", "yuzustu": "yatan_bas_tarafindan"}
STOPS = (2.10, 2.02, 1.98, 1.90, 1.82, 1.78, 1.74, 1.70)
BAND = (1.8, 2.0)
Z = 1.96
SIGMA_LIMIT = (BAND[1] - BAND[0]) / 2 / Z      # 0.05102 m


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def stats(err, sig_model=None):
    e = np.asarray(err, float)
    if e.size == 0:
        return {"n": 0}
    out = {"n": int(e.size), "bias_m": r3(e.mean()), "abs_median_m": r3(np.median(abs(e))),
           "abs_p90_m": r3(np.percentile(abs(e), 90)), "sigma_m": r3(e.std(ddof=1) if e.size > 1 else np.nan),
           "min_m": r3(e.min()), "max_m": r3(e.max())}
    if sig_model is not None:
        s = np.asarray(sig_model, float)
        out["model_sigma_median_m"] = r3(np.median(s))
        out["coverage_1.96_model_sigma"] = r3(np.mean(abs(e) <= Z * s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--config", default=str(RT_DIR / "tracking_config.json"))
    a = ap.parse_args()
    p, cfg = load_tracking_config(a.config)
    rt = PerceptionRuntime(p.parent / cfg["runtime_config"], sources=("ground",))
    tr = GroundTargetTracker(cfg)
    off = cfg["observation"]["center_offset_m"]
    rows = []
    for run in map(Path, sorted(a.runs)):
        frames = [json.loads(l) for l in open(run / "frames.jsonl")]
        gt = json.load(open(run / "ground_truth.json"))
        gtf = {f["stamp_ns"]: f for f in gt["frames"]}
        v = [x for x in gt["victims"] if x["id"].endswith("_cal")]
        assert len(v) == 1, run
        v = v[0]
        gx, gy = v["center"][:2]
        prev = None
        for m in frames:
            fr = gtf[m["stamp_ns"]]
            cx, cy, cth = fr["chassis_xy_yaw"]
            moving = prev is not None and (math.hypot(cx - prev[0], cy - prev[1]) > 1e-4 or abs(cth - prev[2]) > 1e-4)
            prev = (cx, cy, cth)
            dist_true = math.hypot(gx - cx, gy - cy)
            stop = min(STOPS, key=lambda s: abs(s - dist_true))
            stop = stop if abs(stop - dist_true) < 0.015 and not moving else None
            rgb, th, d = load_npz_triplet(run / m["file"])
            out = rt.infer("ground", m["stamp_ns"], rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
            D = d.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            obs = tr.ver.observations(out, th, D)
            best = None
            for ob in obs:
                if not ob.depth_ok or ob.center_model is None:
                    continue
                ws = geom3.cam_to_world(ob.center_c[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                dd = math.hypot(ws[0] - gx, ws[1] - gy)
                if dd < 1.5 and (best is None or dd < best[0]):
                    best = (dd, ob, ws)
            row = {"run": run.name, "victim": v["id"], "pose": v["pose"], "group": GROUP[v["pose"]],
                   "stamp_ns": m["stamp_ns"], "moving": moving, "stop_m": stop, "dist_true": round(dist_true, 4),
                   "detected": best is not None}
            if best is not None:
                _, ob, ws = best
                ray = ob.surface_c / max(np.linalg.norm(ob.surface_c), 1e-9)
                wo = geom3.cam_to_world((ob.surface_c + ray * off)[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                cm = ob.center_model
                row.update({"posture_detected": cm["posture"], "mode": cm.get("mode", cm["posture"]),
                            "edge": bool(ob.edge), "occl": bool(ob.occl),
                            "derr_fixed": round(math.hypot(wo[0] - cx, wo[1] - cy) - dist_true, 4),
                            "derr_body": round(math.hypot(ws[0] - cx, ws[1] - cy) - dist_true, 4),
                            "cerr_body": round(math.hypot(ws[0] - gx, ws[1] - gy), 4),
                            "sigma_model": round(float(cm["sigma_center_h_m"]), 4)})
            rows.append(row)
        print(run.name, sum(r["detected"] for r in rows if r["run"] == run.name), "/",
              sum(r["run"] == run.name for r in rows), flush=True)

    # analiz kumesi: duran, tespit edilen, kenarda kesik olmayan, 1.5-2.5 m kareler
    use = [r for r in rows if r["detected"] and r["stop_m"] is not None and not r["edge"]]
    res = {"band_m": BAND, "z": Z, "sigma_limit_m": round(SIGMA_LIMIT, 5),
           "frames_total": len(rows), "frames_stationary_at_stop": sum(r["stop_m"] is not None for r in rows),
           "frames_used": len(use),
           "detection_at_stops": {g: r3(np.mean([r["detected"] for r in rows if r["group"] == g and r["stop_m"]]))
                                  for g in sorted(set(GROUP.values()))},
           "groups": {}}
    for g in sorted(set(GROUP.values())):
        sel = [r for r in use if r["group"] == g]
        vics = sorted({r["victim"] for r in sel})
        pc = {}
        for r in sel:
            pc[r["posture_detected"]] = pc.get(r["posture_detected"], 0) + 1
        G = {"victims": vics, "posture_detected_counts": pc,
             "fixed_offset": stats([r["derr_fixed"] for r in sel]),
             "body_model_v6": stats([r["derr_body"] for r in sel], [r["sigma_model"] for r in sel]),
             "by_victim_body_v6": {v: stats([r["derr_body"] for r in sel if r["victim"] == v]) for v in vics},
             "by_stop_body_v6": {}}
        for s in STOPS:
            e = [r["derr_body"] for r in sel if r["stop_m"] == s]
            if not e:
                continue
            st = stats(e)
            est = s + np.median(e)                     # kestirilen mesafe medyani
            sd = st["sigma_m"] or 0.0
            st["true_in_band"] = BAND[0] <= s <= BAND[1]
            st["est_median_m"] = r3(est)
            st["interval_1.96_inside_band"] = bool(BAND[0] <= est - Z * sd and est + Z * sd <= BAND[1])
            G["by_stop_body_v6"][f"{s:.2f}"] = st
        # LOVO: yanlilik ve sigma iki kazazededen, denetim ucuncude
        lovo = {}
        for h in vics:
            fit = np.array([r["derr_body"] for r in sel if r["victim"] != h])
            te = np.array([r["derr_body"] for r in sel if r["victim"] == h])
            if fit.size < 2 or te.size == 0:
                continue
            b, s = fit.mean(), fit.std(ddof=1)
            # kazazedeler arasi yanlilik farki da belirsizlige girer (yapay kucultme yok)
            vb = [np.mean([r["derr_body"] for r in sel if r["victim"] == v]) for v in vics if v != h]
            s_tot = math.sqrt(s * s + (np.var(vb, ddof=1) if len(vb) > 1 else 0.0))
            c = te - b
            lovo[h] = {"fit_bias_m": r3(b), "fit_sigma_frame_m": r3(s), "fit_sigma_total_m": r3(s_tot),
                       "test_uncorrected": stats(te), "test_bias_corrected": stats(c),
                       "test_coverage_1.96_fit_sigma_total": r3(np.mean(abs(c) <= Z * s_tot)),
                       "fit_sigma_total_le_limit": bool(s_tot <= SIGMA_LIMIT)}
        G["lovo_bias_correction"] = lovo
        res["groups"][g] = G
    res["all_body_v6"] = stats([r["derr_body"] for r in use], [r["sigma_model"] for r in use])
    res["all_fixed"] = stats([r["derr_fixed"] for r in use])
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    keys = ["run", "victim", "pose", "group", "stamp_ns", "moving", "stop_m", "dist_true", "detected",
            "posture_detected", "mode", "edge", "occl", "derr_fixed", "derr_body", "cerr_body", "sigma_model"]
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1))


if __name__ == "__main__":
    main()
