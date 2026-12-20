#!/usr/bin/env python3
"""Tani: canli Nav2 kosusunda kaydedilen ham kara karelerini (rec_raw_ground.py) takipciye verir ve hedef bellegine
giren HER olcumu (iz, olcum merkezi, kovaryans, govde modeli kipi, kenar/ortulme, kamera konumu) ve iz durumunu yazar.
Takipci koduna dokunmaz: yalniz _kalman_update / _new_track cagrilarini sarar (okuma).
Gercek govde merkezi yalniz hata hesabi icindir.
  python replay_raw_ground.py RAW_DIR --center X Y --out OUT.jsonl [--runtime DIR]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("--center", nargs=2, type=float, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--runtime", default=str(Path(__file__).resolve().parents[2]))
ap.add_argument("--radius", type=float, default=1.5, help="bu yaricaptaki izler/olcumler yazilir")
A = ap.parse_args()
sys.path.insert(0, A.runtime)
from victim_tracker import TrackedGroundRuntime  # noqa: E402

raw = Path(A.raw)
frames = [json.loads(l) for l in open(raw / "frames.jsonl")]
odo = [json.loads(l) for l in open(raw / "odometry.jsonl")]
tfs = [json.loads(l) for l in open(raw / "tf_map_odom.jsonl")]
odo.sort(key=lambda r: r["stamp_ns"])
tfs.sort(key=lambda r: r["stamp_ns"])
trt = TrackedGroundRuntime(str(Path(A.runtime) / "tracking_config.json"))
trt.set_map_validation(True, "replay")
tk = trt.tracker
C = np.array(A.center)
cur = {"T_map_odom": None, "events": []}


def to_map(p):
    T = cur["T_map_odom"]
    if T is None:
        return None
    x, y, yaw = T
    return [x + math.cos(yaw) * p[0] - math.sin(yaw) * p[1], y + math.sin(yaw) * p[0] + math.cos(yaw) * p[1]]


orig_ku, orig_nt = tk._kalman_update, tk._new_track


def ku(tr, z, R):
    before = tr["x"].copy()
    orig_ku(tr, z, R)
    cur["events"].append(("upd", tr["id"], z.copy(), R.copy(), before, tr["x"].copy(), tr["P"].copy()))


def nt(z, R, now):
    tr = orig_nt(z, R, now)
    cur["events"].append(("new", tr["id"], z.copy(), R.copy(), None, tr["x"].copy(), tr["P"].copy()))
    return tr


tk._kalman_update = ku
tk._new_track = nt


def yaw_of(q):
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))


oi = ti = 0
out = open(A.out, "w")
for f in frames:
    st = f["stamp_ns"]
    while oi < len(odo) and odo[oi]["stamp_ns"] <= st + 60_000_000:
        r = odo[oi]
        trt.add_odometry(r["stamp_ns"], "rescue_ugv/odom", "rescue_ugv/chassis", r["xyz"], r["quat_xyzw"])
        oi += 1
    while ti < len(tfs) and tfs[ti]["stamp_ns"] <= st:
        r = tfs[ti]
        trt.add_transform(r["stamp_ns"], "map", "rescue_ugv/odom", r["xyz"], r["quat_xyzw"])
        cur["T_map_odom"] = (r["xyz"][0], r["xyz"][1], yaw_of(r["quat_xyzw"]))
        ti += 1
    arr = np.load(raw / f["file"])
    cur["events"] = []
    res = trt.step(st, rgb=arr["rgb"], thermal=arr["thermal"], depth=arr["depth"],
                   sensor_stamps_ns=f["sensor_stamps_ns"])
    obs_by_track = {}
    for t in res["targets"]:
        obs_by_track[t["target_id"]] = t
    ev = []
    for kind, tid, z, R, before, after, P in cur["events"]:
        zm, am = to_map(z), to_map(after)
        if zm is None or (math.dist(zm, C) > A.radius and math.dist(am, C) > A.radius):
            continue
        t = obs_by_track.get(tid) or {}
        ce = (t.get("position", {}).get("estimated_center", {}) or {}).get("center_estimation") or {}
        lo = (t.get("observations") or {})
        ev.append({"kind": kind, "track": tid,
                   "z_err": round(math.dist(zm, C), 3), "z_map": [round(v, 3) for v in zm],
                   "z_sigma_h": round(math.sqrt(max(np.linalg.eigvalsh(R[:2, :2]).max(), 0)), 3),
                   "x_err_before": None if before is None else round(math.dist(to_map(before), C), 3),
                   "x_err_after": round(math.dist(am, C), 3),
                   "P_sigma_h": round(math.sqrt(max(np.linalg.eigvalsh(P[:2, :2]).max(), 0)), 3),
                   "mode": ce.get("mode"), "posture": ce.get("posture"), "axial": ce.get("axial_constraint"),
                   "views_used": ce.get("views_used"), "vbr": ce.get("visible_body_ratio"),
                   "partial": ce.get("partial_view"),
                   "last_obs": (lo.get("last_observation") if isinstance(lo, dict) else None)})
    rob = None
    if oi > 0 and cur["T_map_odom"] is not None:
        rm = to_map(odo[oi - 1]["xyz"][:2])
        rob = {"xy": [round(v, 3) for v in rm], "range_to_center": round(math.dist(rm, C), 3),
               "bearing_from_center_deg": round(math.degrees(math.atan2(rm[1] - C[1], rm[0] - C[0])), 1)}
    out.write(json.dumps({"stamp_s": round(st / 1e9, 2), "robot": rob, "events": ev}) + "\n")
out.close()
print("bitti", len(frames), "kare ->", A.out)
