#!/usr/bin/env python3
"""V8 canli deney degerlendirmesi: reports/live/<dunya>/<deney>.jsonl.gz + gt_<deney>.json.
GT YALNIZ burada kullanilir (hedef kimligi/konum hatasi); algilama girdisi degildir.

Olculer (deney basina):
  id_per_gt        her GT kazazedeye atanan kimlik kumesi (kalici kimlik: 1 beklenir)
  id_switches      bir kazazedenin kimliginin zaman icinde degismesi
  false_merge      tek kimligin >= 2 farkli GT kazazedeye ait konumda gorulmesi
  duplicate_ids    ayni anda ayni GT kazazedeye >= 2 kimlik (cift sayim)
  pos_err          kazazede kimliginin map_xy'si - GT (map'e cevrilmis) [m] (yalniz map_xy dolu kayitlar)
  lost_shown_as_target  LOST iken map_xy dolu mu (olmamali)
  history_only_confirmed  gecmis dogrulama var + guncel yok iken CURRENT_CONFIRMATION_SUFFICIENT onerisi (olmamali)
  motion_authorized_true  herhangi bir kayitta motion_authorized=true (olmamali)
  status_timeline  hedef kazazede icin durum gecisleri (zaman, durum)
"""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

MATCH_M = 1.0          # kimlik <-> GT eslesmesi icin en yakin kazazede siniri


def world_to_map(xy, wfm):
    (x, y), yaw = wfm["xy_m"], wfm["yaw_rad"]
    dx, dy = xy[0] - x, xy[1] - y
    c, s = math.cos(-yaw), math.sin(-yaw)
    return (c * dx - s * dy, s * dx + c * dy)


def load(path):
    return [json.loads(l) for l in gzip.open(path, "rt")]


def evaluate(jl, gtf):
    gt = json.loads(Path(gtf).read_text())
    wfm = gt["world_from_map"]
    centers = {v["id"]: world_to_map(v["center"][:2], wfm) for v in gt["victims"]}
    envs = load(jl)
    ids_of = defaultdict(set)
    per_id_gt = defaultdict(lambda: defaultdict(int))
    errs, lost_shown, hist_only, mot = [], 0, 0, 0
    dup = 0
    timeline = defaultdict(list)
    n_rec = 0
    ver_ids_per_frame = []
    flags = defaultdict(int)
    for e in envs:
        mot += int(e["motion_authorized"] is not False)
        for k in ((e.get("frame_check") or {}).get("flags") or []):
            flags[k.split(":")[0] if not k.startswith("SENSOR_STALLED") else k] += 1
        near = defaultdict(list)
        for t in e["targets"]:
            n_rec += 1
            mot += int(t["motion_authorized"] is not False)
            if t["tracking_status"] == "LOST" and t["map_xy"] is not None:
                lost_shown += 1
            if t["historical_confirmation"]["confirmed"] and not t["current_confirmation"]["confirmed"] and \
                    t["recommended_observation"] == "CURRENT_CONFIRMATION_SUFFICIENT":
                hist_only += 1
            pos = t["map_xy"] or t["position_uncertainty"].get("last_known_map_xy")
            if pos is None:
                continue
            gid, gd = min(((g, math.hypot(pos[0] - c[0], pos[1] - c[1])) for g, c in centers.items()),
                          key=lambda a: a[1])
            if gd <= MATCH_M:
                per_id_gt[t["target_id"]][gid] += 1
                ids_of[gid].add(t["target_id"])
                near[gid].append(t["target_id"])
                if t["map_xy"] is not None and t["tracking_status"] != "LOST":
                    errs.append((gid, gd, t["tracking_status"], e["source"], e["tau_s"]))
                tl = timeline[(gid, t["target_id"])]
                st = t["tracking_status"]
                if not tl or tl[-1][1] != st:
                    tl.append((e["tau_s"], st))
        dup += int(any(len(set(v)) > 1 for v in near.values()))
    merged = {i: [g for g, n in d.items() if n >= 3] for i, d in per_id_gt.items()}
    false_merge = {i: g for i, g in merged.items() if len(g) >= 2}
    out = {
        "exp": gt["exp"], "world": gt["world"], "duration_s": gt["duration_s"], "frames": gt["frames"],
        "gt_victims": list(centers), "records": n_rec,
        "id_per_gt": {g: sorted(i) for g, i in ids_of.items()},
        "false_merge": false_merge, "duplicate_id_frames": dup,
        "lost_shown_as_target_records": lost_shown, "history_only_confirmed_recommendations": hist_only,
        "motion_authorized_true_records": mot,
        "pos_err_m": None if not errs else {"n": len(errs), "median": round(float(np.median([x[1] for x in errs])), 3),
                                            "p90": round(float(np.percentile([x[1] for x in errs], 90)), 3),
                                            "max": round(float(max(x[1] for x in errs)), 3)},
        "frame_flags": dict(flags),
        "timeline": {f"{g}:{i}": tl for (g, i), tl in timeline.items()},
        "reported": gt["reported_log"], "perf": gt["perf"], "merge_events": gt["events"],
    }
    # kazazede basina en iyi (guncel) onay zamani ve hedef kimligi
    conf = {}
    for e in envs:
        for t in e["targets"]:
            if t["current_confirmation"]["confirmed"] and t["map_xy"] is not None:
                gid = min(centers, key=lambda g: math.hypot(t["map_xy"][0] - centers[g][0], t["map_xy"][1] - centers[g][1]))
                if math.hypot(t["map_xy"][0] - centers[gid][0], t["map_xy"][1] - centers[gid][1]) <= MATCH_M:
                    conf.setdefault(gid, []).append(e["tau_s"])
    out["current_confirmed_s"] = {g: {"first": min(v), "last": max(v), "n_records": len(v)} for g, v in conf.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for jl in sorted(Path(a.dir).rglob("*.jsonl.gz")):
        gtf = jl.parent / f"gt_{jl.name.replace('.jsonl.gz', '')}.json"
        if gtf.exists():
            r = evaluate(jl, gtf)
            res[f"{r['world']}/{r['exp']}"] = r
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(k, "ids", r["id_per_gt"], "merge", r["false_merge"], "dup", r["duplicate_id_frames"], "err", r["pos_err_m"],
              "lost_shown", r["lost_shown_as_target_records"], "hist_only", r["history_only_confirmed_recommendations"],
              "motion", r["motion_authorized_true_records"])


if __name__ == "__main__":
    main()
