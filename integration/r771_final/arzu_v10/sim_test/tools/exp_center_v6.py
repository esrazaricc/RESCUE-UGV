#!/usr/bin/env python3
"""V6 kalibrasyon deneyi: kazazede merkez kestirimi (V5 'yuzey + 0.15 m' ve V6 govde modeli) tek kare hata olcumu.

Her karede kara gozlemleri (MultimodalVerifier.observations) uretilir; derinlikli gozlem, gercek kamera pozuyla dunyaya
tasinip en yakin gercek kazazede merkezine (1.5 m icinde) eslenir. Gercek poz/merkez YALNIZCA olcum icindir.
Rapor: yontem x durus/kip bazinda yatay merkez hatasi (medyan, p90, std), robot-merkez mesafesi 1.5-2.5 m olan
karelerde ayrica; govde modelinin bildirdigi sigma ile kapsama.

  python exp_center_v6.py --runs <kalibrasyon kayitlari> --out ../../reports/V6_CENTER_CALIBRATION.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from evaluate import RT_DIR  # noqa: F401  (sys.path)
import geom3
from perception_runtime import PerceptionRuntime, load_npz_triplet
from victim_tracker import load_tracking_config, GroundTargetTracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(RT_DIR / "tracking_config.json"))
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    p, cfg = load_tracking_config(a.config)
    rt = PerceptionRuntime(p.parent / cfg["runtime_config"], sources=("ground",))
    tr = GroundTargetTracker(cfg)
    rows = []
    for run in map(Path, a.runs):
        frames = [json.loads(l) for l in open(run / "frames.jsonl")][::a.stride]
        gt = json.load(open(run / "ground_truth.json"))
        gtf = {f["stamp_ns"]: f for f in gt["frames"]}
        vic = gt["victims"]
        for m in frames:
            rgb, th, d = load_npz_triplet(run / m["file"])
            out = rt.infer("ground", m["stamp_ns"], rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
            D = d.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            obs = tr.ver.observations(out, th, D)
            fr = gtf[m["stamp_ns"]]
            cx, cy, cth = fr["chassis_xy_yaw"]
            for ob in obs:
                if not ob.depth_ok or ob.center_model is None:
                    continue
                ray = ob.surface_c / max(np.linalg.norm(ob.surface_c), 1e-9)
                old_c = ob.surface_c + ray * cfg["observation"]["center_offset_m"]
                ws_new = geom3.cam_to_world(ob.center_c[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                ws_old = geom3.cam_to_world(old_c[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                best, bd = None, 1.5
                for v in vic:
                    dd = math.hypot(ws_new[0] - v["center"][0], ws_new[1] - v["center"][1])
                    if dd < bd:
                        best, bd = v, dd
                if best is None:
                    continue
                gx, gy = best["center"][:2]
                dist_true = math.hypot(gx - cx, gy - cy)
                e_new = math.hypot(ws_new[0] - gx, ws_new[1] - gy)
                e_old = math.hypot(ws_old[0] - gx, ws_old[1] - gy)
                # robot merkezine mesafe hatasi (yaklasma olcutu)
                d_new = math.hypot(ws_new[0] - cx, ws_new[1] - cy) - dist_true
                d_old = math.hypot(ws_old[0] - cx, ws_old[1] - cy) - dist_true
                cm = ob.center_model
                rows.append({"run": run.name, "victim": best["id"], "kind": best.get("kind"), "pose": best.get("pose"),
                             "posture": cm["posture"], "mode": cm.get("mode", cm["posture"]), "dist_true": dist_true,
                             "err_new": e_new, "err_old": e_old, "derr_new": d_new, "derr_old": d_old,
                             "sigma_new": cm["sigma_center_h_m"], "edge": bool(ob.edge), "occl": bool(ob.occl)})
        print(run.name, len(rows), flush=True)

    def summ(sel):
        if not sel:
            return None
        en = np.array([r["err_new"] for r in sel]); eo = np.array([r["err_old"] for r in sel])
        dn = np.array([r["derr_new"] for r in sel]); do = np.array([r["derr_old"] for r in sel])
        sg = np.array([r["sigma_new"] for r in sel])
        return {"n": len(sel),
                "center_err_h_old": {"median": round(float(np.median(eo)), 3), "p90": round(float(np.percentile(eo, 90)), 3)},
                "center_err_h_new": {"median": round(float(np.median(en)), 3), "p90": round(float(np.percentile(en, 90)), 3)},
                "dist_err_old": {"mean": round(float(do.mean()), 3), "std": round(float(do.std()), 3),
                                 "abs_median": round(float(np.median(abs(do))), 3)},
                "dist_err_new": {"mean": round(float(dn.mean()), 3), "std": round(float(dn.std()), 3),
                                 "abs_median": round(float(np.median(abs(dn))), 3)},
                "new_within_1.96_sigma": round(float(np.mean(en <= 2.4477 * sg)), 3),
                "new_sigma_median": round(float(np.median(sg)), 3)}
    near = [r for r in rows if 1.5 <= r["dist_true"] <= 2.5 and not r["edge"]]
    res = {"runs": [Path(r).name for r in a.runs], "all": summ(rows), "near_1.5_2.5_m_not_edge": summ(near),
           "by_mode_near": {k: summ([r for r in near if r["mode"] == k]) for k in sorted({r["mode"] for r in near})},
           "by_victim_near": {k: summ([r for r in near if r["victim"] == k]) for k in sorted({r["victim"] for r in near})},
           "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows",)}, indent=1))


if __name__ == "__main__":
    main()
