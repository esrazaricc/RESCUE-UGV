#!/usr/bin/env python3
"""V4 ID kaliciligi: odometriye ani duzeltme (SLAM / odometri duzeltmesi benzetimi) eklenerek kayitlarin tekrar oynatilmasi.

  python eval_odom_jump.py --runs ../raw/*_H_victims --out ../../reports/V4_ODOM_JUMP_SIM.json

Her kayit once degistirilmeden, sonra her seviye icin odometri akisina kaydin %40 ve %70 zamanlarinda katki
duzeltme eklenerek oynatilir: o andan sonraki tum odometri pozlari, o anki robot konumu etrafinda dyaw kadar
dondurulur ve robotun ileri yonunde dx kadar kaydirilir (iki sicrama birikir). Kameralar ve gercek poz degismez.
Not: takip odom cercevesindedir; map->odom (SLAM) duzeltmeleri takip girdisine girmez. Bu test, odom'un
kendisinde ani sicrama olursa ID'nin korunup korunmadigini olcer. Seviyeler onceden secildi; esik ayari yapilmadi.
Olculenler (evaluate.run_one): kazazede basina hedef ID sayisi, ID degisimi, yeniden gorunmede ayni ID.
"""
import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

import evaluate

LEVELS = {"none": (0.0, 0.0), "small": (0.15, 2.0), "medium": (0.4, 5.0), "large": (1.0, 15.0)}


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def perturb(odo, frac_times, dx, dyaw_deg):
    t0, t1 = odo[0]["stamp_ns"], odo[-1]["stamp_ns"]
    jumps = [t0 + f * (t1 - t0) for f in frac_times]
    out, R, t = [], np.eye(2), np.zeros(2)          # birikmis duzeltme: p' = R p + t
    ji = 0
    dq_total = [0.0, 0.0, 0.0, 1.0]
    for o in odo:
        while ji < len(jumps) and o["stamp_ns"] >= jumps[ji]:
            p = R @ np.array(o["xyz"][:2]) + t                   # duzeltilmis akistaki anlik konum
            yaw = _yaw(_qmul(dq_total, o["quat_xyzw"]))
            a = math.radians(dyaw_deg)
            Rj = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            tj = p - Rj @ p + dx * np.array([math.cos(yaw), math.sin(yaw)])
            R, t = Rj @ R, Rj @ t + tj
            dq_total = _qmul([0.0, 0.0, math.sin(a / 2), math.cos(a / 2)], dq_total)
            ji += 1
        p = R @ np.array(o["xyz"][:2]) + t
        out.append(dict(o, xyz=[float(p[0]), float(p[1]), o["xyz"][2]], quat_xyzw=_qmul(dq_total, o["quat_xyzw"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default=str(evaluate.RT_DIR / "tracking_config.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for r in map(Path, a.runs):
        odo = [json.loads(l) for l in open(r / "odometry.jsonl")]
        row = {"run": r.name, "levels": {}}
        for name, (dx, dyaw) in LEVELS.items():
            tmp = Path(tempfile.mkdtemp(prefix="odomjump_"))
            try:
                for p in r.iterdir():
                    if p.name != "odometry.jsonl":
                        (tmp / p.name).symlink_to(p.resolve())
                with open(tmp / "odometry.jsonl", "w") as f:
                    for o in (perturb(odo, (0.4, 0.7), dx, dyaw) if dx or dyaw else odo):
                        f.write(json.dumps(o) + "\n")
                s, _ = evaluate.run_one(tmp, 1, a.config)
            finally:
                shutil.rmtree(tmp)
            row["levels"][name] = {
                "jump_dx_m": dx, "jump_dyaw_deg": dyaw,
                "victims": {vid: {k: v[k] for k in ("visible_frames", "v3_observed_frames", "v3_target_ids",
                                                    "id_switches", "reid_events", "reid_same_id", "v3_confirmed")}
                            for vid, v in s["victims"].items()},
                "targets_total": s["v3"]["targets_total"], "fp_targets": s["v3"]["fp_targets"],
                "fp_confirmed_targets": s["v3"]["fp_confirmed_targets"]}
            print(json.dumps({"run": r.name, "level": name,
                              "ids": {k: (len(v["v3_target_ids"]), v["id_switches"], f'{v["reid_same_id"]}/{v["reid_events"]}')
                                      for k, v in row["levels"][name]["victims"].items()}}), flush=True)
        res.append(row)
    Path(a.out).write_text(json.dumps({"levels": LEVELS, "jump_fractions": [0.4, 0.7], "runs": res,
                                       "note": __doc__}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
