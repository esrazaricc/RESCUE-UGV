#!/usr/bin/env python3
"""V7 madde 2-4: aktif gozlem penceresi, kismi ortulme merkezi ve hava-kara eslestirmesi (takip, kosu boyunca).

  python eval_track_v7.py --raw ../raw_v7 --out ../../reports/V7_TRACK.json [--noise] [--runtime <dir>] [--center-only]
Her kosu sifirdan bir TrackedGroundRuntime ile oynatilir (odometri kare damgasindan en fazla 60 ms sonrasina kadar,
evaluate.py ile ayni). map -> odom: baslangic pozu, sabit (static_origin; SLAM duzeltmesi yok).
Her durusta robot hedefe dondugu anda (donus bolumunun son karesi) 2 s gozlem penceresi acilir; ipucu verilmez.
--noise: sentetik sensor gurultusu (RGB sigma 2 seviye, termal sigma 3 cK, derinlik sigma 0.002*d m; kare basina
         sabit tohum). Gercek kamerada duran robotun kareleri ayni olmaz; bu varyant o durumu taklit eder.
Pencere sonunda:
  * durum, nedenler, bagimsiz kare sayilari;
  * hedef kazazedenin izi (map'te gercek merkeze <= 1.0 m) icin robot merkezi cercevesinde merkez hatasi (gercek pozla),
    yanal (bakis isinina dik) ve radyal bilesen, gorunen govde orani, alternatif bakis ihtiyaci;
  * hava-kara eslestirmesi: ayni dunya/gorusun hava kareleri AerialCascadeV6'dan gecirilir, consumable adaylar kara
    hedefleriyle eslestirilir (kosu boyunca ayni eslestirici ve kayit defteri). T2 testi: hedef kazazedenin kara izi
    listeden cikarilir; hava adayinin baska hedefe REACQUIRED vermesi yanlis eslesmedir.
Gercek konumlar yalnizca bu degerlendirmede kullanilir.
"""
import argparse
import zlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--noise", action="store_true")
ap.add_argument("--runtime", default=str(HERE.parent.parent))
ap.add_argument("--center-only", action="store_true")
ap.add_argument("--examples", default=None, help="ornek JSON ciktilarinin yazilacagi klasor")
A = ap.parse_args()
RT = Path(A.runtime).resolve()
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402  (V7 runtime'ini yukler; --runtime farkliysa asagida temizlenir)
for _m in ("target_tracker", "victim_tracker", "multimodal_verifier", "victim_localizer", "perception_runtime",
           "npcompat", "edge_pipeline", "active_observation"):
    sys.modules.pop(_m, None)
sys.path.insert(0, str(RT))
from target_tracker import TrackedGroundRuntime  # noqa: E402

V7 = (RT / "aerial_ground_matching.py").exists() and not A.center_only
if V7:
    from aerial_cascade import AerialCascadeV6  # noqa: E402
    from aerial_ground_matching import AerialGroundMatcher, ground_view_checker  # noqa: E402

GT_MATCH_M = 1.0
AERIAL_GT_M = 1.5


def quat_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def noisy(arr, seed):
    g = np.random.default_rng(seed)
    rgb = np.clip(arr["rgb"].astype(np.int16) + np.round(g.normal(0, 2.0, arr["rgb"].shape)).astype(np.int16), 0, 255
                  ).astype(np.uint8)
    th = np.clip(arr["thermal"].astype(np.int32) + np.round(g.normal(0, 3.0, arr["thermal"].shape)).astype(np.int32),
                 0, 65535).astype(np.uint16)
    d = arr["depth"].astype(np.float32)
    d = d + (g.normal(0, 1.0, d.shape) * 0.002 * np.where(np.isfinite(d), d, 0.0)).astype(np.float32)
    return rgb, th, d


def to_map(p_odom, origin):
    x0, y0, th0 = origin
    c, s = math.cos(th0), math.sin(th0)
    return np.array([x0 + c * p_odom[0] - s * p_odom[1], y0 + s * p_odom[0] + c * p_odom[1]])


def gt_of_xy(xy, victims, lim):
    best, bd = None, lim
    for v in victims:
        d = math.hypot(xy[0] - v["center"][0], xy[1] - v["center"][1])
        if d <= bd:
            best, bd = v["id"], d
    return best


def aerial_candidates(raw, world, view, cache):
    key = (world, view)
    if key in cache:
        return cache[key]
    d = raw / f"AERIAL_{world}_{view}"
    out = []
    if d.exists():
        cas = AerialCascadeV6(str(RT / "aerial_cascade_config.json"))
        for l in open(d / "frames.jsonl"):
            f = json.loads(l)
            tf = f["tf_map_from_optical"]
            cas.add_transform(f["stamp_ns"] - 10**8, tf["frame_id"], tf["child_frame_id"], tf["xyz"], tf["quat_xyzw"])
            cas.add_transform(f["stamp_ns"] + 10**8, tf["frame_id"], tf["child_frame_id"], tf["xyz"], tf["quat_xyzw"])
            arr = np.load(d / f["file"])
            o = cas.step(f["stamp_ns"], rgb=arr["rgb"], thermal=arr["thermal"], depth=arr["depth"],
                         sensor_stamps_ns=f["sensor_stamps_ns"])
            out.append(o)
    cache[key] = out
    return out


def main():
    raw = Path(A.raw)
    runs = sorted(p for p in raw.iterdir() if p.is_dir() and not p.name.startswith("AERIAL")
                  and (p / "scenario.json").exists())
    acache = {}
    windows, finals, aer_rows, aer_t2, dedup = [], [], [], [], []
    examples = {}
    for run in runs:
        sc = json.loads((run / "scenario.json").read_text())
        gt = json.loads((run / "ground_truth.json").read_text())
        frames = [json.loads(l) for l in open(run / "frames.jsonl")]
        odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
        gtf = {f["index"]: f for f in gt["frames"]}
        victims = gt["victims"]
        tgt = gt["target_victim"]
        tv = next(v for v in victims if v["id"] == tgt)
        origin = tuple(gt["odom_origin_world_xy_yaw"])
        T0 = sc["stamp_origin_ns"]
        trt = TrackedGroundRuntime(str(RT / "tracking_config.json"))
        if hasattr(trt, "set_map_validation"):
            trt.set_map_validation(True, "evaluation static_origin (baslangic pozu)")
        has_win = hasattr(trt, "start_observation_window")
        win_starts = {}
        for seg, d, t0, t1 in sc["segments"]:
            if seg == "turn_to_target":
                win_starts[T0 + int(round(t1 * 1e9))] = d
        matcher = AerialGroundMatcher() if V7 else None
        aouts = aerial_candidates(raw, gt["world"], gt["view"], acache) if V7 else []
        acands = [c for o in aouts for c in o["candidates"]]
        oi = 0
        cur_win = None
        win_last = {}
        for f_ in frames:
            if f_["segment"] == "observation_window":
                win_last[f_["stop_distance_m"]] = f_["index"]
        win_last = set(win_last.values())
        done_ws = set()
        ever_rep = {}
        for f in frames:
            st = f["stamp_ns"]
            while oi < len(odo) and odo[oi]["stamp_ns"] <= st + 60_000_000:
                r = odo[oi]
                trt.add_odometry(r["stamp_ns"], r["frame_id"], r["child_frame_id"], r["xyz"], r["quat_xyzw"])
                if hasattr(trt, "add_transform"):
                    trt.add_transform(r["stamp_ns"], "map", "rescue_ugv/odom", (origin[0], origin[1], 0.0),
                                      quat_yaw(origin[2]))
                oi += 1
            arr = np.load(run / f["file"])
            if A.noise:
                rgb, th, dep = noisy(arr, (zlib.crc32(run.name.encode()) & 0xFFFF) * 100000 + f["index"])
            else:
                rgb, th, dep = arr["rgb"], arr["thermal"], arr["depth"]
            due = [ws for ws in win_starts if ws <= st and ws not in done_ws]
            if has_win and due:                    # donus bittigi an (kare damgasi olmasa da pencere orada baslar)
                trt.start_observation_window(max(due))
            if due:
                ws = max(due)
                done_ws.update(due)
                cur_win = {"d": win_starts[ws], "start": ws, "first_index": f["index"]}
            out = trt.step(st, rgb=rgb, thermal=th, depth=dep, sensor_stamps_ns=f["sensor_stamps_ns"])
            ao = out.get("active_observation")
            for t in out["targets"]:
                if t["report"]["reportable"]:
                    ever_rep[t["report"]["report_key"]] = t
            if cur_win is not None and f["index"] in win_last:      # durusun son penceresi karesi (2 s)
                if ao is None:                     # pencere modulu olmayan surum (karsilastirma): yalniz merkez
                    ao = {"status": None, "reasons": [], "window": {"independent_frames": None,
                                                                     "repeated_frames_total": None}, "target_id": None}
                fr0 = gtf[cur_win["first_index"]]
                a0 = np.load(run / frames[[x["index"] for x in frames].index(cur_win["first_index"])]["file"])
                D0 = a0["depth"].astype(np.float32, copy=True)
                D0[~np.isfinite(D0) | (D0 <= 0)] = np.nan
                vis = ev.gt_visibility(a0["thermal"], D0, fr0, victims)[tgt]
                # hedef kazazedenin izi
                ttr, terr = None, None
                cands = []
                for t in out["targets"]:
                    o = t["position"]["estimated_center"]["odom"]
                    if o is None or t["state"] == "EXPIRED":
                        continue
                    xy = to_map(o["xyz_m"], origin)
                    cands.append((math.hypot(xy[0] - tv["center"][0], xy[1] - tv["center"][1]), t, xy))
                cands.sort(key=lambda c: c[0])
                if cands and cands[0][0] <= GT_MATCH_M:
                    ttr = cands[0][1]
                if ttr is not None and ttr["position"]["estimated_center"]["base"] is not None:
                    pb = np.array(ttr["position"]["estimated_center"]["base"]["xyz_m"][:2])
                    x, y, th0 = gtf[f["index"]]["chassis_xy_yaw"]
                    dx, dy = tv["center"][0] - x, tv["center"][1] - y
                    gb = np.array([math.cos(th0) * dx + math.sin(th0) * dy, -math.sin(th0) * dx + math.cos(th0) * dy])
                    e = pb - gb
                    rhat = gb / max(np.linalg.norm(gb), 1e-9)
                    terr = {"h": float(np.linalg.norm(e)), "radial": float(e @ rhat),
                            "lateral": float(e @ np.array([-rhat[1], rhat[0]]))}
                ce = (ttr or {}).get("position", {}).get("estimated_center", {}).get("center_estimation") or {}
                sel = next((t for t in out["targets"] if t["target_id"] == ao["target_id"]), None)
                sel_gt = None
                if sel is not None and sel["position"]["estimated_center"]["odom"] is not None:
                    sel_gt = gt_of_xy(to_map(sel["position"]["estimated_center"]["odom"]["xyz_m"], origin), victims,
                                      GT_MATCH_M)
                w = {"run": run.name, "world": gt["world"], "view": gt["view"], "victim": tgt,
                     "pose": tv.get("pose"), "stop_distance_m": cur_win["d"], "status": ao["status"],
                     "reasons": ao["reasons"], "independent_frames": ao["window"]["independent_frames"],
                     "repeated_frames": ao["window"]["repeated_frames_total"],
                     "selected_target_gt": sel_gt, "target_visible_gt": bool(vis["visible"]),
                     "target_px_gt": int(vis["px"]),
                     "target_track_found": ttr is not None, "target_track_state": ttr["state"] if ttr else None,
                     "center_err_h_m": None if terr is None else round(terr["h"], 3),
                     "center_err_lateral_m": None if terr is None else round(terr["lateral"], 3),
                     "center_err_radial_m": None if terr is None else round(terr["radial"], 3),
                     "visible_body_ratio": ce.get("visible_body_ratio"), "partial_view": ce.get("partial_view"),
                     "alternative_view_required": (ce.get("alternative_view") or {}).get("required"),
                     "track_95_radius_m": (ce.get("center_uncertainty") or {}).get("track_horizontal_95_radius_m"),
                     "axial_constraint": ce.get("axial_constraint"), "center_mode": ce.get("mode")}
                windows.append(w)
                if A.examples and ao["status"] and ao["status"] not in examples:
                    examples[ao["status"]] = {"run": run.name, "stop_distance_m": cur_win["d"],
                                              "active_observation": ao,
                                              "target": next((t for t in out["targets"]
                                                              if t["target_id"] == ao["target_id"]), None)}
                if A.examples and ce.get("partial_view") and "partial_center" not in examples:
                    examples["partial_center"] = {"run": run.name, "stop_distance_m": cur_win["d"], "target": ttr}
                # hava-kara eslestirmesi
                if V7 and acands:
                    gv = ground_view_checker(trt, origin, st)
                    m = matcher.match(acands, out["targets"], st, T_map_odom=origin, ground_view=gv)
                    for r in m["matches"]:
                        a_gt = gt_of_xy(r["aerial_xy_m"], victims, AERIAL_GT_M)
                        g_gt = None
                        if r.get("ground_target_id"):
                            t = next(t for t in out["targets"] if t["target_id"] == r["ground_target_id"])
                            g_gt = gt_of_xy(to_map(t["position"]["estimated_center"]["odom"]["xyz_m"], origin), victims,
                                            GT_MATCH_M)
                        vis_a = ev.gt_visibility(a0["thermal"], D0, fr0, [v for v in victims if v["id"] == a_gt])[a_gt][
                            "visible"] if a_gt else None
                        aer_rows.append({"run": run.name, "view": gt["view"], "stop_distance_m": cur_win["d"],
                                         "status": r["status"], "aerial_gt": a_gt, "ground_gt": g_gt,
                                         "aerial_victim_visible_to_ground_gt": vis_a,
                                         "aerial_err_m": None if a_gt is None else round(math.hypot(
                                             r["aerial_xy_m"][0] - next(v for v in victims if v["id"] == a_gt)["center"][0],
                                             r["aerial_xy_m"][1] - next(v for v in victims if v["id"] == a_gt)["center"][1]), 3),
                                         "euclidean_m": r["euclidean_m"], "d2": r["mahalanobis_d2"],
                                         "checks": r["checks"], "victim_key": r["victim_key"]})
                    if A.examples and "aerial_ground_match" not in examples and any(
                            r["status"] == "REACQUIRED_CONFIRMED" for r in m["matches"]):
                        examples["aerial_ground_match"] = {"run": run.name, "stop_distance_m": cur_win["d"], "result": m}
                    # T2: hedef kazazedenin kara izi (ve takma adlari) yokken
                    if ttr is not None:
                        drop = {ttr["target_id"]}
                        t2 = AerialGroundMatcher()
                        m2 = t2.match(acands, [t for t in out["targets"] if t["target_id"] not in drop], st,
                                      T_map_odom=origin, ground_view=gv)
                        for r in m2["matches"]:
                            if gt_of_xy(r["aerial_xy_m"], victims, AERIAL_GT_M) != tgt:
                                continue
                            aer_t2.append({"run": run.name, "stop_distance_m": cur_win["d"], "status": r["status"],
                                           "wrong_reacquired": r["status"].startswith("REACQUIRED")})
                cur_win = None
        # kosu sonu: hedef bazinda (raporlanabilir) P/R ve kopya sayimi
        last = out
        vis_any = set()
        for f in frames[:: max(1, len(frames) // 40)]:
            a_ = np.load(run / f["file"])
            Dd = a_["depth"].astype(np.float32, copy=True)
            Dd[~np.isfinite(Dd) | (Dd <= 0)] = np.nan
            for vid, r in ev.gt_visibility(a_["thermal"], Dd, gtf[f["index"]], victims).items():
                if r["visible"]:
                    vis_any.add(vid)
        # kosu boyunca bir kez bile raporlanabilir olan hedefler (son karede duran robotun tekrarlari izi LOST yapar);
        # konum: son raporlanan hal
        rep = list(ever_rep.values())
        lab = [gt_of_xy(to_map(t["position"]["estimated_center"]["odom"]["xyz_m"], origin), victims, GT_MATCH_M)
               for t in rep]
        finals.append({"run": run.name, "view": gt["view"], "reportable": len(rep),
                       "tp": len({l for l in lab if l}), "fp": sum(1 for l in lab if l is None),
                       "duplicate_reports": len([l for l in lab if l]) - len({l for l in lab if l}),
                       "visible_victims": len(vis_any), "found_victims": len({l for l in lab if l} & vis_any),
                       "target_found": tgt in set(lab), "fp_sources": [ev.nearest_object(
                           [*to_map(t["position"]["estimated_center"]["odom"]["xyz_m"], origin), 0],
                           {"objects": {"decoys": [], "occluders": [], "likes": [
                               gt["objects"]["distractor"]] if gt["objects"].get("distractor") else []}})
                           for t, l in zip(rep, lab) if l is None]})
        if V7:
            keys = {}
            for it in matcher.registry.items:
                g_ = gt_of_xy(it["xy"], victims, AERIAL_GT_M)
                keys.setdefault(g_, []).append(it["victim_key"])
            dedup.append({"run": run.name, "unique_victims_registry": len(matcher.registry.items),
                          "true_victims_in_registry": len([k for k in keys if k]),
                          "double_counted_victims": sum(1 for k, v in keys.items() if k and len(v) > 1),
                          "non_victim_records": len(keys.get(None, []))})
        print(run.name, "pencere", sum(1 for w in windows if w["run"] == run.name), flush=True)

    def agg_status(sel):
        c = {}
        for w in sel:
            c[str(w["status"])] = c.get(str(w["status"]), 0) + 1
        return c
    res = {"variant": "noise" if A.noise else "raw_sim", "runtime": str(RT.name), "windows": windows,
           "final_targets": finals}
    D_ = sorted({w["stop_distance_m"] for w in windows})
    res["status_by_distance"] = {str(d): agg_status([w for w in windows if w["stop_distance_m"] == d]) for d in D_}
    res["status_by_view"] = {v: agg_status([w for w in windows if w["view"] == v]) for v in sorted({w["view"] for w in windows})}
    vis_w = [w for w in windows if w["target_visible_gt"]]
    res["window_summary"] = {
        "windows": len(windows), "target_visible": len(vis_w),
        "no_evidence_while_visible": sum(1 for w in vis_w if w["status"] == "NO_EVIDENCE"),
        "confirmed_on_non_victim": sum(1 for w in windows if w["status"] == "MULTI_OBSERVATION_CONFIRMED"
                                       and w["selected_target_gt"] is None),
        "confirmed_on_target": sum(1 for w in windows if w["status"] == "MULTI_OBSERVATION_CONFIRMED"
                                   and w["selected_target_gt"] == w["victim"]),
        "independent_frames_per_window_median": float(np.median([w["independent_frames"] for w in windows]))
        if windows and windows[0]["independent_frames"] is not None else None,
        "repeated_frames_per_window_median": float(np.median([w["repeated_frames"] for w in windows]))
        if windows and windows[0]["repeated_frames"] is not None else None}

    def cstats(sel):
        e = [w for w in sel if w["center_err_h_m"] is not None]
        if not e:
            return {"n": 0}
        h = np.array([w["center_err_h_m"] for w in e])
        lat = np.abs([w["center_err_lateral_m"] for w in e])
        rad = np.abs([w["center_err_radial_m"] for w in e])
        alt = [w for w in e if w["alternative_view_required"] is not None]
        return {"n": len(e), "h_median_m": round(float(np.median(h)), 3), "h_p90_m": round(float(np.percentile(h, 90)), 3),
                "lateral_abs_median_m": round(float(np.median(lat)), 3), "radial_abs_median_m": round(float(np.median(rad)), 3),
                "visible_ratio_median": round(float(np.median([w["visible_body_ratio"] for w in e
                                                               if w["visible_body_ratio"] is not None] or [np.nan])), 3),
                "alternative_view_required": sum(1 for w in alt if w["alternative_view_required"]),
                "within_95_radius": sum(1 for w in e if w["track_95_radius_m"] is not None
                                        and w["center_err_h_m"] <= w["track_95_radius_m"]),
                "with_95_radius": sum(1 for w in e if w["track_95_radius_m"] is not None)}
    res["center_by_view"] = {v: cstats([w for w in windows if w["view"] == v]) for v in sorted({w["view"] for w in windows})}
    res["center_by_view_distance"] = {v: {str(d): cstats([w for w in windows if w["view"] == v and w["stop_distance_m"] == d])
                                          for d in D_} for v in sorted({w["view"] for w in windows})}
    res["center_occluded_by_pose"] = {p: cstats([w for w in windows if w["view"] == "ortulu" and w["pose"] == p])
                                      for p in sorted({w["pose"] for w in windows if w["pose"]})}
    tp = sum(f["tp"] for f in finals)
    fp = sum(f["fp"] for f in finals)
    vv = sum(f["visible_victims"] for f in finals)
    fv = sum(f["found_victims"] for f in finals)
    pr = tp / (tp + fp) if tp + fp else None
    rc = fv / vv if vv else None
    res["track_level_prf"] = {"reportable_tp": tp, "reportable_fp": fp, "visible_victims": vv, "found_victims": fv,
                              "precision": None if pr is None else round(pr, 3), "recall": None if rc is None else round(rc, 3),
                              "f1": None if not (pr and rc) else round(2 * pr * rc / (pr + rc), 3),
                              "duplicate_reports": sum(f["duplicate_reports"] for f in finals),
                              "target_victim_found_runs": sum(f["target_found"] for f in finals), "runs": len(finals)}
    if V7:
        def acount(sel):
            c = {}
            for r in sel:
                c[r["status"]] = c.get(r["status"], 0) + 1
            return c
        reac = [r for r in aer_rows if r["status"].startswith("REACQUIRED")]
        res["aerial_ground"] = {
            "rows": len(aer_rows), "status_counts": acount(aer_rows),
            "status_by_distance": {str(d): acount([r for r in aer_rows if r["stop_distance_m"] == d]) for d in D_},
            "reacquired": len(reac),
            "reacquired_correct": sum(1 for r in reac if r["aerial_gt"] and r["aerial_gt"] == r["ground_gt"]),
            "reacquired_wrong": sum(1 for r in reac if r["aerial_gt"] != r["ground_gt"]),  # biri kazazede digeri degil ya da farkli kazazede
            "reacquired_non_victim_pair": sum(1 for r in reac if r["aerial_gt"] is None and r["ground_gt"] is None),
            "confirmed_correct": sum(1 for r in reac if r["status"] == "REACQUIRED_CONFIRMED" and r["aerial_gt"]
                                     and r["aerial_gt"] == r["ground_gt"]),
            "confirmed_non_victim": sum(1 for r in reac if r["status"] == "REACQUIRED_CONFIRMED" and r["aerial_gt"] is None),
            "aerial_candidates_non_victim": sum(1 for r in aer_rows if r["aerial_gt"] is None),
            "not_in_view_while_visible_gt": sum(1 for r in aer_rows if r["status"] == "NOT_IN_GROUND_VIEW"
                                                and r["aerial_victim_visible_to_ground_gt"]),
            "not_reacquired_while_visible_gt": sum(1 for r in aer_rows if r["status"] == "NOT_REACQUIRED"
                                                   and r["aerial_victim_visible_to_ground_gt"]),
            "aerial_error_median_m": round(float(np.median([r["aerial_err_m"] for r in aer_rows
                                                            if r["aerial_err_m"] is not None])), 3) if aer_rows else None,
            "t2_wrong_target_test": {"n": len(aer_t2), "wrong_reacquired": sum(r["wrong_reacquired"] for r in aer_t2),
                                     "status_counts": acount(aer_t2)},
            "dedup": {"runs": len(dedup), "double_counted_victims": sum(d["double_counted_victims"] for d in dedup),
                      "non_victim_records": sum(d["non_victim_records"] for d in dedup), "per_run": dedup},
            "rows_detail": aer_rows}
    Path(A.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    if A.examples:
        Path(A.examples).mkdir(parents=True, exist_ok=True)
        for k, v in examples.items():
            (Path(A.examples) / f"V7_ORNEK_{k}.json").write_text(json.dumps(v, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: res[k] for k in ("status_by_distance", "window_summary", "center_by_view", "track_level_prf")},
                     ensure_ascii=False))
    if V7:
        print(json.dumps({k: v for k, v in res["aerial_ground"].items() if k not in ("rows_detail", "dedup")},
                         ensure_ascii=False))
        print("dedup", json.dumps({k: v for k, v in res["aerial_ground"]["dedup"].items() if k != "per_run"}))


if __name__ == "__main__":
    main()
