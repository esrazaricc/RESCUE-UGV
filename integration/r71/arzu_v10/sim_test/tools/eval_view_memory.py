#!/usr/bin/env python3
"""Esra istegi (17.12.2026): uctan bakista olusan hatali govde merkezi hedef bellegine tasiniyor mu?

Ayni dunyanin ayni kazazedesine farkli yonlerden yaklasan V7 kayitlari (on/arka = govde ekseni boyunca, yan = yandan,
ortulu) TEK bir TrackedGroundRuntime'a arka arkaya verilir (ikinci kosu, ilkinden gap_s sonra baslar). Odometri =
gercek sasi pozu (odom = dunya), boylece lokalizasyon hatasi olcume girmez; yalniz algilama/bellek olculur.
Her bolumun sonunda hedef izin (gercek merkeze <= 1.5 m en yakin iz) merkez hatasi (geometrik govde merkezi).
Gercek konumlar yalnizca bu degerlendirmede kullanilir.

  python eval_view_memory.py --raw ../raw_v7 --out ../../reports/VIEW_MEMORY.json [--runtime DIR] [--max-stop 3.0]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--runtime", default=str(HERE.parents[1]))
ap.add_argument("--max-stop", type=float, default=3.0, help="yalniz bu mesafeye kadar olan duruslarin kareleri")
ap.add_argument("--gap-s", type=float, default=20.0)
ap.add_argument("--later-frames", type=int, default=0,
                help=">0: 2. ve sonraki bakislarda yalniz 2.0 m durusunun ilk N karesi (canli V001: 5 kare)")
A = ap.parse_args()
sys.path.insert(0, A.runtime)
from victim_tracker import TrackedGroundRuntime  # noqa: E402

SEQS = [("on", "yan"), ("arka", "yan"), ("on", "ortulu"), ("arka", "ortulu"),     # uctan -> alternatif bakis
        ("yan", "on"), ("yan", "arka"), ("ortulu", "on"),                          # alternatif -> uctan (gerileme)
        ("yan", "ortulu"), ("on",), ("arka",), ("yan",), ("ortulu",)]


def qyaw(t):
    return (0.0, 0.0, math.sin(t / 2), math.cos(t / 2))


def frames_of(run):
    gt = json.loads((run / "ground_truth.json").read_text())
    gtf = {f["index"]: f for f in gt["frames"]}
    fr = [json.loads(l) for l in open(run / "frames.jsonl")]
    fr = [f for f in fr if f.get("stop_distance_m") is not None and f["stop_distance_m"] <= A.max_stop]
    return gt, gtf, fr


def target_err(out, c):
    best = None
    for t in out["targets"]:
        o = t["position"]["estimated_center"]["odom"]
        if o is None or t["state"] == "EXPIRED":
            continue
        d = math.hypot(o["xyz_m"][0] - c[0], o["xyz_m"][1] - c[1])
        if best is None or d < best[0]:
            best = (d, t)
    if best is None or best[0] > 1.5:
        return None
    d, t = best
    sig = (t["position"]["estimated_center"]["odom"].get("sigma_h_m"))
    return {"err_m": round(d, 3), "track": t.get("target_id"), "sigma_h_m": sig}


rows = []
raw = Path(A.raw)
for w in ("W1", "W2", "D2"):
    for pose in ("lie", "sit"):
        for seq in SEQS:
            runs = [raw / f"{w}_{v}_{w}V7_{pose}" for v in seq]
            if not all((r / "ground_truth.json").exists() for r in runs):
                continue
            trt = TrackedGroundRuntime(str(Path(A.runtime) / "tracking_config.json"))
            off, last = 0, None
            seg = []
            for k, run in enumerate(runs):
                gt, gtf, fr = frames_of(run)
                if k > 0 and A.later_frames > 0:
                    fr = [f for f in fr if f["stop_distance_m"] == 2.0][:A.later_frames]
                tv = next(v for v in gt["victims"] if v["id"] == gt["target_victim"])
                if fr and last is not None:
                    off = last + int(A.gap_s * 1e9) - fr[0]["stamp_ns"]
                out = None
                for f in fr:
                    st = f["stamp_ns"] + off
                    x, y, th = gtf[f["index"]]["chassis_xy_yaw"]
                    for s in (st - 1_000_000, st):
                        trt.add_odometry(s, "rescue_ugv/odom", "rescue_ugv/chassis", (x, y, 0.0), qyaw(th))
                        trt.add_transform(s, "map", "rescue_ugv/odom", (0.0, 0.0, 0.0), qyaw(0.0))
                    arr = np.load(run / f["file"])
                    out = trt.step(st, rgb=arr["rgb"], thermal=arr["thermal"], depth=arr["depth"],
                                   sensor_stamps_ns={kk: v + off for kk, v in f["sensor_stamps_ns"].items()})
                    last = st
                seg.append({"view": seq[k], "frames": len(fr),
                            **(target_err(out, tv["center"]) or {"err_m": None})})
            rows.append({"world": w, "pose": pose, "seq": "->".join(seq), "segments": seg})
            print(w, pose, "->".join(seq), [(s["view"], s["err_m"]) for s in seg], flush=True)
Path(A.out).write_text(json.dumps({"note": __doc__.strip().splitlines()[0], "max_stop_m": A.max_stop,
                                   "gap_s": A.gap_s, "later_frames": A.later_frames, "runtime": A.runtime, "rows": rows}, indent=1))
