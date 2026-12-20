#!/usr/bin/env python3
"""Sahra live5/6/7 kayitlarini V6.x ile yeniden oynatir (TESHIS, bagimsiz test degil, simulasyon).
Kullanim: python replay_live.py <kod_dizini> <kayit_koku> <cikti.json>

Poz: frames.jsonl robot_pose_map (map->chassis) ve map_odom (map->odom) -> odom->chassis = map_odom^-1 * robot_pose_map.
Yaklasik gercek (odometri zinciri): dunya->chassis = spawn (test.sdf rescue_ugv pozu) * odom->chassis.
  DiffDrive tekerlek odometrisi; Gazebo gercek pozu DEGIL ama AMCL'den bagimsiz.
Kazazede gercek noktasi: mesh sinir kutusu merkezi (Sahra victim_center.py / gorev victim.xy).
Olculenler (robot merkezi = rescue_ugv/chassis, yatay):
  d_true      : odometri zinciriyle robot -> kazazede kutu merkezi
  d_kalman    : position.estimated_center (Kalman) -> robot (Sahra adaptorunun okudugu deger; odom'da, AMCL'siz)
  d_approach  : approach.center_distance_horizontal_m.median (12 karelik pencere)
  d_frame     : o karenin govde modeli merkezi (gozlem kazazedeye en yakin olan)
"""
import json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np

code, root, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(code))
from perception_runtime import PerceptionRuntime  # noqa: E402
from victim_tracker import TrackedGroundRuntime  # noqa: E402

SPAWN = (-12.77, -1.19, 0.0)
RUNS = [("live5_140745", "v01-G4", "victim_01", False),
        ("live6_141408", "v01-G5", "victim_01", True),
        ("live7_142425", "v02-G1", "victim_02", True)]
rt = PerceptionRuntime(code / "config.json", sources=("ground",))


def T2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4); T[0, 0], T[0, 1], T[1, 0], T[1, 1], T[0, 3], T[1, 3] = c, -s, s, c, x, y
    return T


def yaw_q(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


res = {"code": str(code), "note": __doc__.strip().splitlines()[0], "runs": []}
for run, task, vic, noisy in RUNS:
    rows = [json.loads(l) for l in open(root / run / "frames.jsonl")]
    tk = json.loads((root / "gorevler" / f"{task}.json").read_text())
    V = np.array(tk["victim"]["xy"], float)
    arr_ns = tk["arrival_clock_ns"]
    T_w_o = T2(*SPAWN)
    tr = TrackedGroundRuntime(code / "tracking_config.json", runtime=rt)
    ver, loc = tr.tracker.ver, tr.tracker.loc
    per, match = [], Counter()
    for r in rows:
        t = r["stamp_ns"]
        x, y, yaw = r["robot_pose_map"]
        mo = r["map_odom"]
        T_m_o = T2(mo["translation"][0], mo["translation"][1], yaw_q(mo["quat_xyzw"]))
        T_o_b = np.linalg.inv(T_m_o) @ T2(x, y, yaw)
        qz = math.atan2(T_o_b[1, 0], T_o_b[0, 0])
        tr.add_odometry(t, "rescue_ugv/odom", "rescue_ugv/chassis", [T_o_b[0, 3], T_o_b[1, 3], 0.0],
                        [0.0, 0.0, math.sin(qz / 2), math.cos(qz / 2)])
        a = dict(np.load(root / run / r["file"]))
        g = tr.step(t, rgb=a["rgb"], thermal=a["thermal"], depth=a["depth"],
                    sensor_stamps_ns=dict.fromkeys(("rgb", "thermal", "depth"), t))
        # kayittaki ciktiyla tutarlilik
        rec = {x_["target_id"]: x_["state"] for x_ in r["targets"]}
        mine = {x_["target_id"]: x_["state"] for x_ in g["targets"]}
        match["ayni" if rec == mine else "farkli"] += 1
        T_w_b = T_w_o @ T_o_b
        bw = T_w_b[:2, 3]
        d_true = float(np.linalg.norm(V - bw))
        # kazazedeye karsilik gelen iz: odom->dunya zinciriyle kazazedeye en yakin (<= 1 m)
        best = None
        for x_ in g["targets"]:
            p = x_["position"]["estimated_center"]["odom"]["xyz_m"]
            pw = (T_w_o @ np.array([p[0], p[1], 0, 1.0]))[:2]
            e = float(np.linalg.norm(pw - V))
            if e <= 1.0 and (best is None or e < best[0]):
                best = (e, x_, pw)
        row = {"t_s": round(t / 1e9, 2), "durgun": t >= arr_ns, "d_true": round(d_true, 3),
               "robot_w": [round(float(v), 3) for v in bw], "robot_map": [round(x, 3), round(y, 3)],
               "amcl_minus_odomzincir_m": round(float(np.hypot(x - bw[0], y - bw[1])), 3),
               "iz": None}
        if best:
            e, x_, pw = best
            ap = x_["approach"]
            cd = ap["center_distance_horizontal_m"]
            p = x_["position"]["estimated_center"]["odom"]["xyz_m"]
            d_k = float(np.hypot(p[0] - T_o_b[0, 3], p[1] - T_o_b[1, 3]))
            row["iz"] = {"id": x_["target_id"], "state": x_["state"], "d_kalman": round(d_k, 3),
                         "kalman_konum_hatasi_m": round(e, 3),
                         "d_approach": cd["median"], "sigma_total": cd["sigma_total_m"], "interval": cd["interval_m"],
                         "approach_status": ap["status"],
                         "crit_false": [c for c, v in x_["verification"]["criteria"].items() if not v],
                         "ap_false": [c for c, v in ap["criteria"].items() if not v]}
        # kare olcumu (govde modeli)
        D = a["depth"].astype(np.float32, copy=True); D[~np.isfinite(D) | (D <= 0)] = np.nan
        gi = rt.infer("ground", 0, rgb=a["rgb"], thermal=a["thermal"], depth=a["depth"],
                      sensor_stamps_ns=dict.fromkeys(("rgb", "thermal", "depth"), 0))
        obs = [o for o in ver.observations(gi, a["thermal"], D) if o.depth_ok and o.center_model is not None]
        fb = None
        for o in obs:
            cb, _ = loc.base_from_camera(o.center_c, o.cov_center_c)
            cw = (T_w_b @ np.array([cb[0], cb[1], 0, 1.0]))[:2]
            e = float(np.linalg.norm(cw - V))
            if e <= 1.0 and (fb is None or e < fb[0]):
                fb = (e, o, cb, cw)
        if fb:
            e, o, cb, cw = fb
            cm = o.center_model
            # hata bileseni robot cercevesinde: isinsal (robottan uzaklasan +) ve yanal
            vb = np.linalg.inv(T_w_b) @ np.array([V[0], V[1], 0, 1.0])
            u = vb[:2] / np.linalg.norm(vb[:2])
            err = cb[:2] - vb[:2]
            row["kare"] = {"d_frame": round(float(np.hypot(cb[0], cb[1])), 3), "merkez_hatasi_m": round(e, 3),
                           "isinsal_m": round(float(err @ u), 3), "yanal_m": round(float(err @ np.array([-u[1], u[0]])), 3),
                           "posture": cm.get("posture"), "mode": cm.get("mode"),
                           "top_m": round(cm.get("top_m"), 3), "l_vis": _r if (_r := cm.get("visible_length_m")) is None else round(_r, 3),
                           "w_vis": None if cm.get("visible_width_m") is None else round(cm["visible_width_m"], 3),
                           "cross_w": None if cm.get("cross_width_m") is None else round(cm["cross_width_m"], 3),
                           "axis_cos": None if cm.get("axis_to_ray_cos") is None else round(cm["axis_to_ray_cos"], 3),
                           "edge": bool(o.edge), "occl": bool(o.occl), "near_h": round(o.nearest_h_m, 3),
                           "sigma_radial": round(cm["sigma_radial_m"], 3)}
        per.append(row)
    st = [r for r in per if r["durgun"]]
    stk = [r for r in st if r["iz"]]
    stf = [r for r in st if r.get("kare")]
    states = [r["iz"]["state"] if r["iz"] else "iz_yok" for r in st]
    first_conf = next((r["t_s"] for r in st if r["iz"] and r["iz"]["state"] == "MULTI_OBSERVATION_CONFIRMED"), None)
    summ = {"kosu": run, "gorev": task, "kazazede": vic, "gurultu": noisy, "kare": len(per),
            "kayitla_durum_eslesmesi": dict(match),
            "varis_s": arr_ns / 1e9, "durgun_kare": len(st),
            "gazebo_yerine_odom_zinciri_d_true_medyan": med([r["d_true"] for r in st]),
            "amcl_minus_odomzincir_medyan_m": med([r["amcl_minus_odomzincir_m"] for r in st]),
            "d_kalman_medyan": med([r["iz"]["d_kalman"] for r in stk]),
            "kalman_konum_hatasi_medyan": med([r["iz"]["kalman_konum_hatasi_m"] for r in stk]),
            "d_approach_medyan": med([r["iz"]["d_approach"] for r in stk]),
            "d_frame_medyan": med([r["kare"]["d_frame"] for r in stf]),
            "kare_hata_medyan_m": med([r["kare"]["d_frame"] - r["d_true"] for r in stf]),
            "kare_isinsal_medyan": med([r["kare"]["isinsal_m"] for r in stf]),
            "kare_yanal_medyan": med([r["kare"]["yanal_m"] for r in stf]),
            "kare_merkez_hatasi_medyan": med([r["kare"]["merkez_hatasi_m"] for r in stf]),
            "mod": dict(Counter(f'{r["kare"]["posture"]}/{r["kare"]["mode"]}' for r in stf)),
            "l_vis_medyan": med([r["kare"]["l_vis"] for r in stf]), "w_vis_medyan": med([r["kare"]["w_vis"] for r in stf]),
            "top_medyan": med([r["kare"]["top_m"] for r in stf]), "axis_cos_medyan": med([r["kare"]["axis_cos"] for r in stf]),
            "occl_kare": sum(r["kare"]["occl"] for r in stf), "edge_kare": sum(r["kare"]["edge"] for r in stf),
            "durgun_durumlar": dict(Counter(states)), "durgun_ilk_onay_s": first_conf,
            "durgun_onay_dusus_s": next((r["t_s"] for r in st if first_conf and r["t_s"] > first_conf and r["iz"]
                                         and r["iz"]["state"] != "MULTI_OBSERVATION_CONFIRMED"), None),
            "durgun_approach_status": dict(Counter(r["iz"]["approach_status"] for r in stk))}
    res["runs"].append({"ozet": summ, "kareler": per})
    print(json.dumps(summ, ensure_ascii=False), flush=True)
out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
