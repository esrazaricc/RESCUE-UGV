#!/usr/bin/env python3
"""V6.3 yanlis hedef eslestirme testi (SIMULASYON; gercek poz/merkez yalniz degerlendirmede kullanilir).

Takipci her kayitta kare kare calistirilir; her karede gorev noktasi sorgulari yapilir ve iki kural karsilastirilir:
  euclid030 : en yakin hedef <= 0,30 m ise MATCH (Sahra supervisor kontrolu ile ayni mantik)
  mahal95+euclid030 : match_point MATCH verir VE secilen hedef <= 0,30 m (onerilen birlesik kullanim)
  mahal95   : target_matching.match_point (Mahalanobis, chi2 2sd %95)
Sorgular (yalniz yakinda -3 m- hedef olan kazazedeler icin):
  T1 dogru hedef   : nokta = kazazedenin gercek merkezi. Basari = kendi hedefiyle MATCH. Yanlis = baska hedefle MATCH.
  T2 hedef yok     : nokta = kazazede merkezi, ama O KAZAZEDENIN hedefleri aday listesinden cikarilir (kazazede
                     gorulmemis/kacirilmis). 2 m icinde baska aday varsa sayilir. Her MATCH = YANLIS HEDEF.
  T3 kaydirilmis   : nokta = merkez + 0,5 / 0,8 / 1,2 m (8 yon). Kendi hedefiyle MATCH orani = ayirt edememe.
Lokalizasyon: 'exact' (odom orijini Gazebo'dan) ve 'loc010' (her kosuda sabit 0,10 m kayma + 0,10 m sigma ek kovaryans).
Hedef sahipligi: hedefin dunya konumuna 1,0 m icindeki en yakin kazazede; yoksa sicak nesne/tuzak; yoksa bilinmiyor.

  python eval_matching_v63.py --code <runtime dizini> --matcher <target_matching.py dizini> --runs ... --out x.json
  python eval_matching_v63.py --code ... --matcher ... --live <sahra_live567 koku> --out x.json
"""
import argparse
import json
import zlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OFFSETS = (0.5, 0.8, 1.2)
DIRS = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
VARIANTS = {"exact": 0.0, "loc010": 0.10}


def T2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4); T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[0, 3], T[1, 3] = c, -s, s, c, x, y
    return T


def yaw_q(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def euclid_rule(cands_world, q, limit=0.30):
    best = None
    for c in cands_world:
        d = float(np.hypot(*(c["xy"] - q)))
        if best is None or d < best[0]:
            best = (d, c)
    if best is None:
        return "NO_CANDIDATE", None
    return ("MATCH", best[1]) if best[0] <= limit else ("NO_MATCH", best[1])


def to_targets_json(cands, yaw_off, shift):
    """match_point'in okudugu alanlar (odom tahmini + kovaryans); dunya donusumu T_map_odom ile verilir."""
    return [{"target_id": c["id"], "state": c["state"], "observed_this_frame": c["observed"],
             "report": {"reportable": c["reportable"], "report_key": c["id"]}, "identity": {},
             "position": {"estimated_center": {"odom": {"xyz_m": [c["xo"][0], c["xo"][1], 0.0],
                                                         "covariance_m2": [[c["C"][0][0], c["C"][0][1], 0], [c["C"][1][0], c["C"][1][1], 0],
                                                                           [0, 0, 1]]}}}} for c in cands]


class Acc:
    def __init__(self):
        self.c = defaultdict(Counter)

    def add(self, key, outcome):
        self.c[key][outcome] += 1

    def out(self):
        return {"|".join(k): dict(v) for k, v in sorted(self.c.items())}


def evaluate_frames(frames, victims, nonvictims, origin_fn, acc, matcher, rng_shift, tag):
    """frames: [{targets: [...odom...]}]; origin_fn(i) -> (x, y, yaw) dunya<-odom."""
    for i, fr in enumerate(frames):
        ox, oy, oyaw = origin_fn(i)
        R = np.array([[math.cos(oyaw), -math.sin(oyaw)], [math.sin(oyaw), math.cos(oyaw)]])
        base = [c for c in fr if c["state"] != "EXPIRED"]
        for c in base:
            c["xw_true"] = R @ np.asarray(c["xo"]) + np.array([ox, oy])
            own, bd = None, 1.0
            for v in victims:
                d = float(np.hypot(*(c["xw_true"] - v["xy"])))
                if d <= bd:
                    own, bd = v["id"], d
            if own is None:
                own = "nonvictim" if any(float(np.hypot(*(c["xw_true"] - n))) <= 1.0 for n in nonvictims) else "unknown"
            c["owner"] = own
        for var, sh in VARIANTS.items():
            shift = rng_shift * sh
            extra = np.eye(2) * sh ** 2
            Tmo = (ox + shift[0], oy + shift[1], oyaw)
            for c in base:
                c["xy"] = c["xw_true"] + shift
            for v in victims:
                q = np.asarray(v["xy"], float)
                near = [c for c in base if float(np.hypot(*(c["xy"] - q))) <= 3.0]
                if not near:
                    continue
                own_ok = any(c["owner"] == v["id"] for c in base)
                # T1
                if own_ok:
                    st, b = euclid_rule(base, q)
                    acc.add((tag, var, "T1", "euclid030"), "dogru" if st == "MATCH" and b["owner"] == v["id"] else (
                        "YANLIS_HEDEF" if st == "MATCH" else "yeniden_gozlem"))
                    m = matcher.match_point(to_targets_json(base, 0, 0), q, T_map_odom=Tmo, extra_cov_xy=extra,
                                            require_confirmed=False)
                    own_of = {c["id"]: c["owner"] for c in base}
                    acc.add((tag, var, "T1", "mahal95"), "dogru" if m["status"] == "MATCH" and own_of[m["target_id"]] == v["id"]
                            else ("YANLIS_HEDEF" if m["status"] == "MATCH" else "yeniden_gozlem"))
                    acc.add((tag, var, "T1", "mahal95_durum"), m["status"])
                    ok2 = m["status"] == "MATCH" and m["euclidean_m"] <= 0.30
                    acc.add((tag, var, "T1", "mahal95+euclid030"), "dogru" if ok2 and own_of[m["target_id"]] == v["id"]
                            else ("YANLIS_HEDEF" if ok2 else "yeniden_gozlem"))
                # T2
                others = [c for c in base if c["owner"] != v["id"]]
                if any(float(np.hypot(*(c["xy"] - q))) <= 2.0 for c in others):
                    st, b = euclid_rule(others, q)
                    acc.add((tag, var, "T2", "euclid030"), "YANLIS_HEDEF" if st == "MATCH" else "yeniden_gozlem")
                    m = matcher.match_point(to_targets_json(others, 0, 0), q, T_map_odom=Tmo, extra_cov_xy=extra,
                                            require_confirmed=False)
                    acc.add((tag, var, "T2", "mahal95"), "YANLIS_HEDEF" if m["status"] == "MATCH" else "yeniden_gozlem")
                    acc.add((tag, var, "T2", "mahal95+euclid030"), "YANLIS_HEDEF" if m["status"] == "MATCH" and m["euclidean_m"] <= 0.30 else "yeniden_gozlem")
                    nearest = min(others, key=lambda c: float(np.hypot(*(c["xy"] - q))))
                    acc.add((tag, var, "T2", "en_yakin_aday"), nearest["owner"] if nearest["owner"] in ("nonvictim", "unknown") else "baska_kazazede")
                # T3
                if own_ok:
                    own_of = {c["id"]: c["owner"] for c in base}
                    mine = [c for c in base if c["owner"] == v["id"]]
                    smaj = min(float(np.sqrt(max(np.linalg.eigvalsh(np.asarray(c["C"]) + extra).max(), 0))) for c in mine)
                    sb = "sig<=0.15" if smaj <= 0.15 else ("sig0.15-0.30" if smaj <= 0.30 else "sig>0.30")
                    acc.add((tag, var, "T3_sigma_dagilimi", "own_target"), sb)
                    for off in OFFSETS:
                        for dx, dy in DIRS:
                            qq = q + off * np.array([dx, dy])
                            st, b = euclid_rule(base, qq)
                            acc.add((tag, var, f"T3_{off}", "euclid030"), "kabul" if st == "MATCH" else "red")
                            acc.add((tag, var, f"T3_{off}_{sb}", "euclid030"), "kabul" if st == "MATCH" else "red")
                            m = matcher.match_point(to_targets_json(base, 0, 0), qq, T_map_odom=Tmo, extra_cov_xy=extra,
                                                    require_confirmed=False)
                            acc.add((tag, var, f"T3_{off}", "mahal95"), "kabul" if m["status"] == "MATCH" else "red")
                            acc.add((tag, var, f"T3_{off}_{sb}", "mahal95"), "kabul" if m["status"] == "MATCH" else "red")
                            acc.add((tag, var, f"T3_{off}", "mahal95+euclid030"), "kabul" if m["status"] == "MATCH" and m["euclidean_m"] <= 0.30 else "red")


def target_rows(out):
    rows = []
    for t in out["targets"]:
        o = t["position"]["estimated_center"]["odom"]
        if o is None or o.get("xyz_m") is None:
            continue
        C = np.asarray(o["covariance_m2"], float)[:2, :2]
        rows.append({"id": t["target_id"], "state": t["state"], "observed": bool(t.get("observed_this_frame")),
                     "reportable": bool((t.get("report") or {}).get("reportable")),
                     "dup": bool((t.get("identity") or {}).get("possible_duplicate_of")),
                     "xo": [float(o["xyz_m"][0]), float(o["xyz_m"][1])], "C": C.tolist()})
    return [r for r in rows if not r["dup"]]


def run_sim(run, code, acc, matcher):
    from victim_tracker import TrackedGroundRuntime
    from perception_runtime import load_npz_triplet
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    victims = [{"id": v["id"], "xy": np.asarray(v["center"][:2], float)} for v in gt["victims"]]
    ob = gt.get("objects") or {}
    nonv = [np.array([o["x"], o["y"]]) for k in ("likes", "decoys") for o in (ob.get(k) or []) if "x" in o]
    origin = gt["odom_origin_world_xy_yaw"]
    trt = TrackedGroundRuntime(code / "tracking_config.json")
    oi, fr_rows = 0, []
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        fr_rows.append(target_rows(out))
    rng = np.random.default_rng(zlib.crc32(run.name.encode()))
    ang = rng.uniform(0, 2 * math.pi)
    evaluate_frames(fr_rows, victims, nonv, lambda i: origin, acc, matcher, np.array([math.cos(ang), math.sin(ang)]),
                    "sim")


LIVE = [("live5_140745", "v01-G4"), ("live6_141408", "v01-G5"), ("live7_142425", "v02-G1")]
LIVE_VICTIMS = {"victim_01": (-13.55, -3.74), "victim_02": (-11.187042683964673, -6.1436800983221405),
                "victim_03": (13.682050807568876, -7.65)}
SPAWN = (-12.77, -1.19, 0.0)


def run_live(root, code, acc, matcher, amcl_acc):
    from victim_tracker import TrackedGroundRuntime
    from perception_runtime import PerceptionRuntime
    rt = PerceptionRuntime(code / "config.json", sources=("ground",))
    victims = [{"id": k, "xy": np.asarray(v, float)} for k, v in LIVE_VICTIMS.items()]
    for run, task in LIVE:
        rows = [json.loads(l) for l in open(root / run / "frames.jsonl")]
        tk = json.loads((root / "gorevler" / f"{task}.json").read_text())
        arr = tk["arrival_clock_ns"]
        trt = TrackedGroundRuntime(code / "tracking_config.json", runtime=rt)
        fr_rows, amcl_T, still = [], [], []
        for r in rows:
            t = r["stamp_ns"]
            x, y, yaw = r["robot_pose_map"]
            mo = r["map_odom"]
            Tmo = T2(mo["translation"][0], mo["translation"][1], yaw_q(mo["quat_xyzw"]))
            T_o_b = np.linalg.inv(Tmo) @ T2(x, y, yaw)
            qz = math.atan2(T_o_b[1, 0], T_o_b[0, 0])
            trt.add_odometry(t, "rescue_ugv/odom", "rescue_ugv/chassis", [T_o_b[0, 3], T_o_b[1, 3], 0.0],
                             [0.0, 0.0, math.sin(qz / 2), math.cos(qz / 2)])
            a = dict(np.load(root / run / r["file"]))
            out = trt.step(t, rgb=a["rgb"], thermal=a["thermal"], depth=a["depth"],
                           sensor_stamps_ns=dict.fromkeys(("rgb", "thermal", "depth"), t))
            if t >= arr:                                    # yalniz duruş kareleri
                fr_rows.append(target_rows(out))
                amcl_T.append((mo["translation"][0], mo["translation"][1], yaw_q(mo["quat_xyzw"])))
        evaluate_frames(fr_rows, victims, [], lambda i: SPAWN, acc, matcher, np.array([1.0, 0.0]), f"live:{run}")
        # gercek AMCL map->odom ile (Sahra'nin kullandigi), ek kovaryans 0,10 m
        for i, fr in enumerate(fr_rows):
            ox, oy, oyaw = amcl_T[i]
            Rm = np.array([[math.cos(oyaw), -math.sin(oyaw)], [math.sin(oyaw), math.cos(oyaw)]])
            for v in victims:
                q = v["xy"]
                if not fr:
                    continue
                cw = [dict(c, xy=Rm @ np.asarray(c["xo"]) + np.array([ox, oy])) for c in fr if c["state"] != "EXPIRED"]
                if not cw or min(float(np.hypot(*(c["xy"] - q))) for c in cw) > 3.0:
                    continue
                st, b = euclid_rule(cw, q)
                m = matcher.match_point(to_targets_json(cw, 0, 0), q, T_map_odom=(ox, oy, oyaw),
                                        extra_cov_xy=np.eye(2) * 0.01, require_confirmed=False)
                amcl_acc.add((f"live:{run}", "amcl", v["id"], "euclid030"), st)
                amcl_acc.add((f"live:{run}", "amcl", v["id"], "mahal95"), m["status"])
                amcl_acc.add((f"live:{run}", "amcl", v["id"], "euclid_m"), round(float(np.hypot(*(b["xy"] - q))), 2) if b else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--matcher", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--live", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    code = Path(a.code)
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(Path(a.matcher)))
    import target_matching as matcher
    acc, amcl_acc = Acc(), Acc()
    for r in a.runs:
        print("run", r, flush=True)
        run_sim(Path(r), code, acc, matcher)
    if a.live:
        run_live(Path(a.live), code, acc, matcher, amcl_acc)
    res = {"code": str(code), "note": __doc__.strip().splitlines()[0], "results": acc.out(), "live_amcl": amcl_acc.out()}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
