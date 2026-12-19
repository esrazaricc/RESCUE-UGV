#!/usr/bin/env python3
"""V2 / V3 karsilastirmali degerlendirme (simulasyon kayitlari uzerinde).

  python evaluate.py --runs ../raw/* --out ../../reports/V3_SIM_RESULTS.json [--stride 1]
Calisma: her kayit icin TrackedGroundRuntime (V2 runtime + V3 takip) sifirdan; odometri, kare zaman damgasindan
en fazla 60 ms sonrasina kadar gelmis kabul edilir (gercek akis gibi). Gercek poz (ground_truth.json) yalnizca
burada, olcum icin kullanilir; runtime/takip girdisi degildir.

Gercek gorunurluk (kare x kazazede): insan bandindaki (300-318 K) gecerli derinlikli pikseller gercek kamera
pozuyla dunyaya tasinir; kazazedenin govde dogru parcasina yatayda <= 0.5 m ve z <= boy + 0.3 m olanlar o
kazazedeye aittir. Gorunur: >= 12 piksel (V2 hipotez esigiyle ayni). Kategoriler: uzak (> 10 m),
kenar (piksel goruntu kenarinda), ortulu (FOV icindeki govde noktalarinin >= %30'u onunde nesne var).
Tespit-eslesme (goruntu uzayi): tespit kutusu (+3 px) icinde kazazedenin gorunur piksellerinden >= 5 tane.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RT_DIR = HERE.parent.parent
sys.path.insert(0, str(RT_DIR))
sys.path.insert(0, str(HERE))
import geom3  # noqa: E402
from perception_runtime import load_npz_triplet  # noqa: E402
from target_tracker import TrackedGroundRuntime  # noqa: E402

VIS_MIN_PX, FAR_M, OCC_FRAC = 12, 10.0, 0.30
MATCH_MIN_PX = 5


def seg_dist(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(L2, 1e-9), 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def gt_visibility(th, D, fr, victims):
    """Her kazazede icin gorunur piksel kumesi ve kategoriler."""
    warm = (th >= 30000) & (th <= 31800) & np.isfinite(D) & (D > 0.1) & (D < 30)
    vs, us = np.nonzero(warm)
    res = {}
    if len(vs):
        P = geom3.cam_to_world(geom3.backproject(us, vs, D[vs, us]), fr["camera_xyz"], fr["camera_rpy"])
    for v in victims:
        r = {"px": 0, "uv": None}
        if len(vs):
            d = seg_dist(P[:, 0], P[:, 1], v["foot"], v["head"])
            m = (d <= 0.5) & (P[:, 2] <= v["height_m"] + 0.3)
            r["px"] = int(m.sum())
            r["uv"] = (us[m], vs[m])
        c = np.array(v["center"])
        pc = geom3.world_to_cam(c, fr["camera_xyz"], fr["camera_rpy"])[0]
        r["range_m"] = float(np.linalg.norm(pc))
        # govde noktalari (FOV ve ortulme)
        pts = []
        for t in np.linspace(0, 1, 9):
            x = v["foot"][0] + t * (v["head"][0] - v["foot"][0])
            y = v["foot"][1] + t * (v["head"][1] - v["foot"][1])
            pts.append((x, y, v["height_m"] * 0.6))
        pcs = geom3.world_to_cam(np.array(pts), fr["camera_xyz"], fr["camera_rpy"])
        u, vv, z = geom3.project(pcs)
        inf = (z > 0.1) & (u >= 0) & (u < geom3.W) & (vv >= 0) & (vv < geom3.H)
        occl = 0
        for k in np.nonzero(inf)[0]:
            dz = D[int(vv[k]), int(u[k])]
            if np.isfinite(dz) and dz < z[k] - 0.3:
                occl += 1
        r["in_fov_points"] = int(inf.sum())
        r["occluded_fraction"] = occl / max(int(inf.sum()), 1)
        r["visible"] = r["px"] >= VIS_MIN_PX
        if r["visible"]:
            uu, vv2 = r["uv"]
            r["edge"] = bool(uu.min() <= 2 or vv2.min() <= 2 or uu.max() >= geom3.W - 3 or vv2.max() >= geom3.H - 3
                             or inf.sum() < 9 and inf.sum() > 0)
        else:
            r["edge"] = False
        r["far"] = r["range_m"] > FAR_M
        r["occluded"] = r["occluded_fraction"] >= OCC_FRAC
        res[v["id"]] = r
    return res


def box_match(bbox, vis):
    """bbox (x0,y0,x1,y1 piksel, dahil) -> en cok pikselini iceren gorunur kazazede (yoksa None)."""
    x0, y0, x1, y1 = bbox
    best, bn = None, 0
    for vid, r in vis.items():
        if not r["visible"]:
            continue
        uu, vv = r["uv"]
        n = int(((uu >= x0 - 3) & (uu <= x1 + 3) & (vv >= y0 - 3) & (vv <= y1 + 3)).sum())
        if n >= MATCH_MIN_PX and n > bn:
            best, bn = vid, n
    return best


def odom_to_world(p, origin):
    x0, y0, th0 = origin
    c, s = math.cos(th0), math.sin(th0)
    return np.array([x0 + c * p[0] - s * p[1], y0 + s * p[0] + c * p[1], p[2]])


def nearest_object(pw, gt):
    best, bd = "background", 1.5
    for o in gt["objects"]["decoys"]:
        d = math.hypot(pw[0] - o["x"], pw[1] - o["y"])
        if d < bd:
            best, bd = f"decoy_{o['temperature_k']}K", d
    for o in gt["objects"]["likes"]:
        d = math.hypot(pw[0] - o["x"], pw[1] - o["y"]) - 0.7
        if d < bd:
            best, bd = f"like:{o['kind']}", d
    for o in gt["objects"]["occluders"]:
        d = math.hypot(pw[0] - o["x"], pw[1] - o["y"]) - 0.5
        if d < bd:
            best, bd = f"occluder_{o['type']}", d
    return best


MAP_TF_MODE = os.environ.get("RESCUE_MAP_TF", "static_origin")
TF_WAIT_NS = int(float(os.environ.get("RESCUE_TF_WAIT_S", "0.1")) * 1e9)


def run_one(run, stride, cfg_path, keep_frames=False):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")][::stride]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    gtf = {f["stamp_ns"]: f for f in gt["frames"]}
    victims = gt["victims"]
    origin = gt["odom_origin_world_xy_yaw"]
    trt = TrackedGroundRuntime(cfg_path)
    oi = 0
    per_frame = []
    lat_v2, lat_v3 = [], []
    v2_fp_dets, v2_fp_rt = [], 0
    v2_frames_with_fp = 0
    v3_obs_assign = {}         # target -> {victim/None: count}
    v3_target_first_state = {}
    victim_track = {v["id"]: [] for v in victims}    # (frame_i, target_id or None, visible, cats)
    v2_victim_frames = {v["id"]: [] for v in victims}
    pos_err, pos_err_world = [], []
    v2_pos_err = []
    v3_pos_err_cover = []
    states_by_victim = {v["id"]: {} for v in victims}
    confirm_time = {}
    first_vis = {}
    first_det_v3, first_det_v2 = {}, {}
    map_err, map_cover, map_err_reliable, map_status_counts, map_samples = [], [], [], {}, []
    slam = {"last": None, "T": None, "rng": np.random.default_rng(0), "rows": None, "i": 0}
    if MAP_TF_MODE != "slam_real" and hasattr(trt, "set_map_validation"):
        trt.set_map_validation(True, f"evaluation map tf mode {MAP_TF_MODE}")
    example = []
    for i, m in enumerate(frames):
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        if hasattr(trt, "add_transform"):
            # V5: map -> odom TF (map = Gazebo dunyasi). Yalniz map koordinati ciktisini olcmek icindir.
            #  static_origin: odom orijini = baslangic pozu, sabit (SLAM duzeltmesi yok; odometri kaymasi hataya girer)
            #  slam_sim     : SLAM benzeri duzeltme. 1 Hz'de map->odom = T_dunya_sasi(gercek) * T_odom_sasi^-1
            #                 + gurultu (0.05 m, 1 derece); slam_toolbox gibi her karede en son duzeltme yayinlanir.
            #                 Gercek SLAM degildir; zaman eslemeli TF yolunu ve kayma duzeltmesini olcer.
            if MAP_TF_MODE == "slam_real":
                # V6: gercek slam_toolbox ciktisi (slam_replay.py -> <run>/slam_tf.jsonl). Bu karenin zamanina kadar
                # yayinlanmis map->odom ornekleri (slam_toolbox transform_timeout kadar ileri damgali olabilir) verilir.
                if slam["rows"] is None:
                    slam["rows"] = [json.loads(l) for l in open(run / "slam_tf.jsonl")] if (
                        run / "slam_tf.jsonl").exists() else []
                    slam["i"] = 0
                    info = json.load(open(run / "slam_info.json")) if (run / "slam_info.json").exists() else {}
                    ok = all(v for _, v in info.get("lifecycle", [])) and info.get("map_to_odom_samples", 0) > 0
                    trt.set_map_validation(ok, "slam_toolbox lifecycle active and map->odom published (slam_info.json)"
                                           if ok else "slam_toolbox output missing")
                rows = slam["rows"]
                # TF sorgusu canli sistemde kisa sure bekler (tf2 lookup timeout); burada 0.1 s (< slam transform_timeout)
                while slam["i"] < len(rows) and rows[slam["i"]]["received_clock_ns"] <= s + TF_WAIT_NS:
                    r = rows[slam["i"]]
                    trt.add_transform(r["stamp_ns"], r["frame_id"], r["child_frame_id"], r["xyz"], r["quat_xyzw"])
                    slam["i"] += 1
            elif MAP_TF_MODE == "slam_sim":
                if slam["last"] is None or s - slam["last"] >= 1_000_000_000:
                    To, why = trt.tracker.poses.lookup(s)
                    if To is not None:
                        gx, gy, gth = gtf[s]["chassis_xy_yaw"]
                        Tw = np.eye(4)
                        Tw[:2, :2] = [[math.cos(gth), -math.sin(gth)], [math.sin(gth), math.cos(gth)]]
                        Tw[:2, 3] = (gx, gy)
                        Tw[2, 3] = To[2, 3]
                        Tm = Tw @ np.linalg.inv(To)
                        yaw = math.atan2(Tm[1, 0], Tm[0, 0]) + math.radians(slam["rng"].normal(0, 1.0))
                        slam["T"] = (float(Tm[0, 3] + slam["rng"].normal(0, 0.05)),
                                     float(Tm[1, 3] + slam["rng"].normal(0, 0.05)), yaw)
                        slam["last"] = s
                if slam["T"] is not None:
                    x0, y0, th0 = slam["T"]
                    trt.add_transform(s, "map", trt.cfg["frames"]["odom_frame_id"], (x0, y0, 0.0),
                                      (0.0, 0.0, math.sin(th0 / 2), math.cos(th0 / 2)))
            else:
                x0, y0, th0 = origin
                trt.add_transform(s, "map", trt.cfg["frames"]["odom_frame_id"], (x0, y0, 0.0),
                                  (0.0, 0.0, math.sin(th0 / 2), math.cos(th0 / 2)))
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        lat_v2.append(out["latency_ms"]["total"])
        lat_v3.append(out["tracking"]["total_latency_ms"])
        fr = gtf[s]
        D = d.astype(np.float64)
        D[~np.isfinite(D) | (D <= 0)] = np.nan
        vis = gt_visibility(th, D, fr, victims)
        for vid, r in vis.items():
            if r["visible"] and vid not in first_vis:
                first_vis[vid] = s
        # ---- V2 (kare bazli): RGB adaylari + THERMAL_DEPTH_HYPOTHESIS
        v2_hit = set()
        fp_here = 0
        for c in out["candidates"]:
            b = c["bbox_xyxy"]
            bb = (int(b[0]), int(b[1]), int(math.ceil(b[2])) - 1, int(math.ceil(b[3])) - 1)
            vm = box_match(bb, vis)
            if vm:
                v2_hit.add(vm)
            else:
                fp_here += 1
                v2_fp_dets.append({"kind": c["status"], "frame": i})
                if c["status"] == "RGB_THERMAL_CANDIDATE":
                    v2_fp_rt += 1
        for h in out["thermal_hypotheses"] or []:
            if h["status"] != "THERMAL_DEPTH_HYPOTHESIS":
                continue
            vm = box_match(tuple(h["bbox_uv"]), vis)
            if vm:
                v2_hit.add(vm)
                # V2'den turetilmis konum: hipotez merkezi + medyan derinlik, odometri pozu ile (V3 ile ayni poz)
                cu, cv = h["centroid_uv"]
                p = geom3.backproject(cu, cv, h["depth_median_m"])
                vv = next(v for v in victims if v["id"] == vm)
                g = geom3.world_to_cam(np.array(vv["center"]), fr["camera_xyz"], fr["camera_rpy"])[0]
                v2_pos_err.append(float(np.hypot(p[0] - g[0], p[2] - g[2])))     # kamera cercevesi, yatay (x,z)
            else:
                fp_here += 1
                pw = None
                cu, cv = h["centroid_uv"]
                p = geom3.backproject(cu, cv, h["depth_median_m"])
                pw = geom3.cam_to_world(p, fr["camera_xyz"], fr["camera_rpy"])[0]
                v2_fp_dets.append({"kind": "THERMAL_DEPTH_HYPOTHESIS", "frame": i, "source": nearest_object(pw, gt)})
        v2_frames_with_fp += fp_here > 0
        for vid in v2_hit:
            first_det_v2.setdefault(vid, s)
        for v in victims:
            r = vis[v["id"]]
            v2_victim_frames[v["id"]].append((r["visible"], v["id"] in v2_hit, r))
        # ---- V3 hedefleri
        obs_match = {}
        for t in out["targets"]:
            tid = t["target_id"]
            v3_target_first_state.setdefault(tid, {"states": set(), "max_state": None, "src": None,
                                                   "confirmed": False})
            v3_target_first_state[tid]["states"].add(t["state"])
            if t["state"] == "MULTI_OBSERVATION_CONFIRMED":
                v3_target_first_state[tid]["confirmed"] = True
            if t["observed_this_frame"] and t["image"] is not None:
                vm = box_match(tuple(t["image"]["bbox_uv"]), vis)
                v3_obs_assign.setdefault(tid, {}).setdefault(vm, 0)
                v3_obs_assign[tid][vm] += 1
                obs_match[tid] = vm
                if vm is None and v3_target_first_state[tid]["src"] is None:
                    pw = odom_to_world(t["position"]["estimated_center"]["odom"]["xyz_m"], origin)
                    v3_target_first_state[tid]["src"] = nearest_object(pw, gt)
        for v in victims:
            r = vis[v["id"]]
            tids = [tid for tid, vm in obs_match.items() if vm == v["id"]]
            victim_track[v["id"]].append((i, tids[0] if tids else None, r["visible"], r))
            if tids:
                first_det_v3.setdefault(v["id"], s)
        # konum hatasi: bu karede gozlenen ve kazazedeyle eslesen hedefler
        for t in out["targets"]:
            vm = obs_match.get(t["target_id"])
            if vm is None:
                continue
            vv = next(v for v in victims if v["id"] == vm)
            od = t["position"]["estimated_center"]["odom"]
            pw = odom_to_world(od["xyz_m"], origin)
            pos_err_world.append(float(np.hypot(pw[0] - vv["center"][0], pw[1] - vv["center"][1])))
            pm = t.get("position_map_m")
            if pm is not None:
                mx, my = pm["xyz_m"][0], pm["xyz_m"][1]
                if MAP_TF_MODE == "slam_real":
                    # SLAM map'i dunyaya esit DEGIL: yalniz degerlendirme icin map orijini = baslangic pozu kabul edilir
                    x0, y0, th0 = origin
                    mx, my = x0 + math.cos(th0) * mx - math.sin(th0) * my, y0 + math.sin(th0) * mx + math.cos(th0) * my
                em = float(np.hypot(mx - vv["center"][0], my - vv["center"][1]))
                map_samples.append((t["target_id"], vm, em, pm["horizontal_95_radius_m"], bool(pm.get("reliable"))))
                map_err.append(em)
                map_cover.append(em <= pm["horizontal_95_radius_m"])
                map_status_counts[pm.get("map_status", "n/a")] = map_status_counts.get(pm.get("map_status", "n/a"), 0) + 1
                if pm.get("reliable"):
                    map_err_reliable.append(em)
            cam = t["position"]["estimated_center"]["camera"]
            g = geom3.world_to_cam(np.array(vv["center"]), fr["camera_xyz"], fr["camera_rpy"])[0]
            pc = cam["xyz_m"]
            e = float(np.hypot(pc[0] - g[0], pc[2] - g[2]))                 # kamera cercevesi, yatay (x,z)
            pos_err.append(e)
            C = np.array(cam["covariance_m2"], float)[np.ix_([0, 2], [0, 2])]
            v3_pos_err_cover.append(e <= 2.4477 * math.sqrt(max(np.linalg.eigvalsh(C).max(), 0.0)))
            states_by_victim[vm].setdefault(t["state"], 0)
            states_by_victim[vm][t["state"]] += 1
            if t["state"] == "MULTI_OBSERVATION_CONFIRMED":
                confirm_time.setdefault(vm, s)
        if keep_frames:
            example.append(out)
        per_frame.append(i)
    # ---- ozet
    # V6: hedef duzeyinde map hatasi: hedef, kayit boyunca cogunlukla eslendigi kazazedeyle karsilastirilir (kare bazli
    # kutu eslesmesinde goruntude kazazedeyle ust uste gelen sicak nesne hedefleri kazazedeye yazilabiliyordu).
    maj = {tid: max(c.items(), key=lambda kv: kv[1])[0] for tid, c in v3_obs_assign.items()}
    tl = [(e, r95, rel) for tid, vm, e, r95, rel in map_samples if maj.get(tid) == vm]
    map_target_level = {"n": len(tl), "median": float(np.median([x[0] for x in tl])) if tl else None,
                        "p90": float(np.percentile([x[0] for x in tl], 90)) if tl else None,
                        "max": float(np.max([x[0] for x in tl])) if tl else None,
                        "within_reported_95_radius": float(np.mean([x[0] <= x[1] for x in tl])) if tl else None,
                        "excluded_frame_matches_to_other_targets": len(map_samples) - len(tl)}
    tp_targets, fp_targets = {}, []
    for tid, cnt in v3_obs_assign.items():
        best = max(cnt.items(), key=lambda kv: kv[1])
        tot = sum(cnt.values())
        if best[0] is not None and best[1] / tot >= 0.5:
            tp_targets.setdefault(best[0], []).append(tid)
        else:
            fp_targets.append({"target_id": tid, "confirmed": v3_target_first_state[tid]["confirmed"],
                               "states": sorted(v3_target_first_state[tid]["states"]),
                               "source": v3_target_first_state[tid]["src"]})
    vic = {}
    for v in victims:
        seq = victim_track[v["id"]]
        vis_frames = [x for x in seq if x[2]]
        matched = [x for x in seq if x[1] is not None]
        ids = [x[1] for x in matched]
        switches = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        # yeniden gorunme olaylari: >= 2 karelik gorunmezlik sonrasi tekrar gorunur
        epis, cur, gap = [], None, 0
        reid_ok, reid_total = 0, 0
        last_id_before_gap = None
        k = 0
        vis_flags = [x[2] for x in seq]
        while k < len(seq):
            if not vis_flags[k]:
                g0 = k
                while k < len(seq) and not vis_flags[k]:
                    k += 1
                if g0 > 0 and k < len(seq) and k - g0 >= 2:
                    prev = [x[1] for x in seq[:g0] if x[1] is not None]
                    after = [x[1] for x in seq[k:k + 6] if x[1] is not None]
                    if prev and after:
                        reid_total += 1
                        reid_ok += after[0] == prev[-1]
                continue
            k += 1
        cats = {"uzak_>10m": [0, 0, 0], "kenar": [0, 0, 0], "ortulu": [0, 0, 0], "tam_gorunur_yakin": [0, 0, 0]}
        v2seq = v2_victim_frames[v["id"]]
        for (fi, tid, visible, r), (_, v2h, _) in zip(seq, v2seq):
            if not visible:
                continue
            keys = []
            if r["far"]:
                keys.append("uzak_>10m")
            if r["edge"]:
                keys.append("kenar")
            if r["occluded"]:
                keys.append("ortulu")
            if not keys:
                keys.append("tam_gorunur_yakin")
            for kk in keys:
                cats[kk][0] += 1
                cats[kk][1] += v2h
                cats[kk][2] += tid is not None
        vic[v["id"]] = {
            "visible_frames": len(vis_frames), "v3_observed_frames": len(matched),
            "v2_detected_frames": sum(1 for x in v2seq if x[1]),
            "v3_detected": v["id"] in tp_targets, "v2_detected": any(x[1] for x in v2seq),
            "v3_confirmed": v["id"] in confirm_time,
            "v3_target_ids": tp_targets.get(v["id"], []), "id_switches": switches,
            "reid_events": reid_total, "reid_same_id": reid_ok,
            "first_visible_to_v3_detect_s": (first_det_v3[v["id"]] - first_vis[v["id"]]) / 1e9
            if v["id"] in first_det_v3 and v["id"] in first_vis else None,
            "first_visible_to_confirm_s": (confirm_time[v["id"]] - first_vis[v["id"]]) / 1e9
            if v["id"] in confirm_time and v["id"] in first_vis else None,
            "v3_states_while_observed": states_by_victim[v["id"]],
            "frames_by_category_[visible,v2_detected,v3_observed]": cats,
            "min_range_m": min((x[3]["range_m"] for x in seq if x[2]), default=None),
            "max_visible_range_m": max((x[3]["range_m"] for x in seq if x[2]), default=None),
        }
    v2_src = {}
    for dct in v2_fp_dets:
        k = dct.get("source", dct["kind"])
        v2_src[k] = v2_src.get(k, 0) + 1
    return {
        "run": run.name, "frames": len(frames), "stride": stride,
        "victims": vic,
        "v3": {"targets_total": len(v3_obs_assign), "tp_targets": sum(len(x) for x in tp_targets.values()),
               "fp_targets": len(fp_targets), "fp_confirmed_targets": sum(1 for f in fp_targets if f["confirmed"]),
               "fp_target_list": fp_targets,
               "position_error_m": {"n": len(pos_err), "median": float(np.median(pos_err)) if pos_err else None,
                                    "p90": float(np.percentile(pos_err, 90)) if pos_err else None},
               "position_error_world_incl_odom_drift_m": {"n": len(pos_err_world),
                    "median": float(np.median(pos_err_world)) if pos_err_world else None,
                    "p90": float(np.percentile(pos_err_world, 90)) if pos_err_world else None},
               "error_within_reported_95_radius": float(np.mean(v3_pos_err_cover)) if v3_pos_err_cover else None,
               "map_position_error_m": {"n": len(map_err),
                                        "median": float(np.median(map_err)) if map_err else None,
                                        "p90": float(np.percentile(map_err, 90)) if map_err else None,
                                        "max": float(np.max(map_err)) if map_err else None,
                                        "within_reported_95_radius": float(np.mean(map_cover)) if map_cover else None,
                                        "map_tf_mode": MAP_TF_MODE, "status_counts": map_status_counts,
                                        "target_level": map_target_level,
                                        "reliable_only": {"n": len(map_err_reliable),
                                                          "median": float(np.median(map_err_reliable)) if map_err_reliable else None,
                                                          "p90": float(np.percentile(map_err_reliable, 90)) if map_err_reliable else None}}},
        "v2": {"fp_detections": len(v2_fp_dets), "fp_rgb_thermal_candidates": v2_fp_rt,
               "frames_with_fp": v2_frames_with_fp, "fp_by_kind_or_source": v2_src,
               "position_error_m_from_hypothesis": {"n": len(v2_pos_err),
                                                    "median": float(np.median(v2_pos_err)) if v2_pos_err else None,
                                                    "p90": float(np.percentile(v2_pos_err, 90)) if v2_pos_err else None}},
        "latency_ms_pc": {"v2_p50": float(np.percentile(lat_v2, 50)), "v2_p95": float(np.percentile(lat_v2, 95)),
                          "v3_p50": float(np.percentile(lat_v3, 50)), "v3_p95": float(np.percentile(lat_v3, 95))},
        "_pos_err": pos_err, "_pos_err_world": pos_err_world, "_v2_pos_err": v2_pos_err, "_lat_v2": lat_v2, "_lat_v3": lat_v3,
    }, example


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--config", default=str(RT_DIR / "tracking_config.json"))
    a = ap.parse_args()
    res = []
    t0 = time.time()
    for r in a.runs:
        rr, _ = run_one(Path(r), a.stride, a.config)
        res.append(rr)
        print(r, round(time.time() - t0, 1), "s", json.dumps({k: rr[k] for k in ("v3", "v2")}, default=str)[:400],
              flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
