#!/usr/bin/env python3
"""Esra'nin ham replay paketi (ARZU_V2_TAM_REPLAY_20261211) uzerinde iki profilin ayri testi -> reports/REPLAY_V2.json

Salt okuma; esik secimi/ayari YAPILMAZ; zaman damgalari ve metadata degistirilmez.
  stationary_ground/ : 20 kara uclusu (ayni goruntunun farkli damgali tekrarlari; bagimsiz ornek degil)
      validation ve compatibility ayri calistirilir; compatibility, eski sistemin STATIONARY_CAPTURE.json ciktisiyla
      (rgb_boxes, thermal_boxes, depth_evidence) karsilastirilir; kara termal hipotez kanali raporlanir.
  motion_event/      : yalnizca RGB PNG mevcut (ham termal/derinlik YOK, uretilmez). RGB modeli iki profilde calistirilir,
      REPORT.json'daki RGB kutusu/guveni ile karsilastirilir; eski fusion_v3 metrikleri yalnizca referans olarak aktarilir.
  aerial/            : 5 hava uclusu; RGB kutulari AERIAL_RGB_REPLAY.json ile, termal adaylar ve eslesmeler
      aerial_candidates_v2 / rescue_aerial_live_replay ciktilariyla karsilastirilir; algoritmik farklar listelenir.
  runtime_reference/ : Esra'nin V1 shadow replay ciktisi ile V2 validation profili karsilastirilir.

Calistirma: python tools/replay_v2.py --data ~/rescue_ugv/v2_data
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import perception_runtime as pr  # noqa: E402
from edge_pipeline import pre  # noqa: E402
from perception_runtime import PerceptionRuntime, linear_sum_assignment, load_npz_triplet, to_json  # noqa: E402

SENSORS = ("rgb", "thermal", "depth")
VOLATILE = ("latency_ms", "stamp_ns", "sensor_stamps_ns")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def triplet_hash(a):
    h = hashlib.sha256()
    for x in a:
        h.update(str((x.shape, x.dtype)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter = float(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod())
    union = float(np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod()) - inter
    return inter / union if union > 0 else 0.0


def box_compare(new, old):
    """Kutu listesi karsilastirmasi (piksel ve guven farki; Esra shadow araciyla ayni tolerans: 0.1 px, 0.001)."""
    if not new or not old:
        return {"runtime": len(new), "reference": len(old), "matched": 0, "max_box_error_px": None,
                "max_conf_error": None, "within_tolerance": len(new) == len(old)}
    cost = np.array([[np.max(np.abs(np.array(a["xyxy"]) - np.array(b["xyxy"]))) for b in old] for a in new])
    ii, jj = linear_sum_assignment(cost)
    err = [float(cost[i, j]) for i, j in zip(ii, jj)]
    ce = [abs(float(new[i]["confidence"]) - float(old[j]["confidence"])) for i, j in zip(ii, jj)]
    return {"runtime": len(new), "reference": len(old), "matched": sum(x <= .1 and y <= .001 for x, y in zip(err, ce)),
            "max_box_error_px": round(max(err), 4), "max_conf_error": round(max(ce), 6),
            "within_tolerance": len(new) == len(old) and max(err) <= .1 and max(ce) <= .001}


def strip(out):
    """Ayni goruntu tekrarlarini karsilastirmak icin: damga, gecikme ve damgaya bagli kimlikler cikarilir."""
    o = {k: v for k, v in out.items() if k not in VOLATILE}
    o["candidates"] = [{k: v for k, v in c.items() if k != "candidate_id"} for c in out["candidates"]]
    if out["thermal_hypotheses"] is not None:
        o["thermal_hypotheses"] = [{k: v for k, v in h.items() if k != "hypothesis_id"} for h in out["thermal_hypotheses"]]
    return o


def read_capture(root, name, expected):
    d = json.loads((root / name).read_text(encoding="utf-8"))
    checks = {"completed": d["completed"] == expected and len(d["samples"]) == expected, "stamps_exact": True,
              "stamps_unique_increasing": True, "rgb_sha256_match": None}
    rows, last = [], -1
    for r in d["samples"]:
        st = r["stamps_ns"]
        checks["stamps_exact"] &= all(st[s] == st["rgb"] for s in SENSORS) and r["skew_ms"] == 0
        checks["stamps_unique_increasing"] &= st["rgb"] > last
        last = st["rgb"]
        a = load_npz_triplet(root / r["file"])
        if "rgb_sha256" in r:
            ok = hashlib.sha256(a[0].tobytes()).hexdigest() == r["rgb_sha256"]
            checks["rgb_sha256_match"] = ok if checks["rgb_sha256_match"] is None else checks["rgb_sha256_match"] and ok
        rows.append((r, a))
    return d, rows, checks


def raw_max_score(rt, rgb):
    m = rt.models["ground"]
    x, _ = pre(Image.fromarray(rgb), m.imgsz)
    raw = m.s.run(None, {m.inp.name: x})[0]
    return float(raw[0, 4].max())


def ground_section(rt, root):
    cap, rows, checks = read_capture(root, "STATIONARY_CAPTURE.json", 20)
    model_sha = rt.models["ground"].sha256
    checks["reference_model_and_profile"] = (cap["model_sha256"] == model_sha and cap["confidence"] == .5
                                             and cap["nms_iou"] == .45)
    frames, outs = [], {"validation": [], "compatibility": []}
    for r, (rgb, th, d) in rows:
        st = {s: r["stamps_ns"][s] for s in SENSORS}
        f = {"file": r["file"], "stamp_ns": st["rgb"], "triplet_sha256": triplet_hash((rgb, th, d)),
             "warm_pixels_300_318K": int(np.count_nonzero((th >= 30000) & (th <= 31800))),
             "warm_pixels_valid_depth_0.1_30m": int(np.count_nonzero((th >= 30000) & (th <= 31800) & np.isfinite(d)
                                                                     & (d > .1) & (d < 30)))}
        for p in ("validation", "compatibility"):
            o = rt.infer("ground", st["rgb"], rgb, th, d, st, profile=p)
            to_json(o)
            outs[p].append(o)
            f[p] = {"sensor_status": o["sensor_status"], "candidate_count": o["candidate_count"],
                    "candidate_statuses": [c["status"] for c in o["candidates"]],
                    "thermal_hypothesis_count": o["thermal_hypothesis_count"],
                    "thermal_hypotheses": [{k: h[k] for k in ("status", "bbox_uv", "warm_pixels", "valid_depth_pixels",
                                                               "valid_depth_fraction", "depth_median_m")}
                                           for h in o["thermal_hypotheses"]],
                    "latency_total_ms": o["latency_ms"]["total"]}
        comp = outs["compatibility"][-1]
        boxes = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in comp["candidates"]]
        acc = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in comp["candidates"]
               if c["status"] == "RGB_THERMAL_CANDIDATE"]
        f["compatibility_vs_old_system"] = {
            "rgb_boxes": box_compare(boxes, r["rgb_boxes"]),
            "thermal_accepted_boxes": box_compare(acc, r["thermal_boxes"]),
            "old_depth_evidence_status": r["depth_evidence"]["status"],
            "old_depth_evidence_candidates": len(r["depth_evidence"]["candidates"])}
        frames.append(f)
    same = {p: all(strip(o) == strip(outs[p][0]) for o in outs[p]) for p in outs}
    rgb0 = rows[0][1][0]
    first = rows[0]
    return {
        "capture_checks": checks,
        "frames": len(rows), "unique_triplets": len({f["triplet_sha256"] for f in frames}),
        "note": "20 kare ayni goruntunun farkli damgali tekrari; bagimsiz dogruluk ornegi DEGIL.",
        "all_frames_identical_output_per_profile": same,
        "stationary_raw_max_rgb_score": {
            "value": round(raw_max_score(rt, rgb0), 6),
            "esra_prior_offline_value": 0.0418,
            "note": "ONNX ham ciktisindaki en yuksek guven (esik/NMS oncesi); compat ve validation conf 0.50 altinda kalir."},
        "compatibility_rgb_agrees_with_old_all_frames": all(f["compatibility_vs_old_system"]["rgb_boxes"]["within_tolerance"] for f in frames),
        "compatibility_thermal_agrees_with_old_all_frames": all(f["compatibility_vs_old_system"]["thermal_accepted_boxes"]["within_tolerance"] for f in frames),
        "per_frame": frames,
        "example_outputs": {p: outs[p][0] for p in outs},
        "_first_stamp": first[0]["stamps_ns"]["rgb"],
    }


def motion_section(rt, root):
    rep = json.loads((root / "REPORT.json").read_text(encoding="utf-8"))
    by_stamp = {s["stamp_ns"]: s for s in rep["samples"]}
    out = {"raw_thermal_depth_available": False,
           "note": ("Hareket anindaki ham termal ve derinlik kaydedilmemis; uretilmedi. Runtime yalnizca RGB ile calistirildi "
                    "(thermal/depth = None -> sensor_status 'missing'). Eski fusion_v3 metrikleri REPORT.json'dan aynen aktarildi."),
           "report_status": rep["status"], "report_model_sha256_matches": rep["model_sha256"] == rt.models["ground"].sha256,
           "report_profile": {"confidence": rep["confidence"], "nms_iou": rep["nms_iou"]}, "images": []}
    for p in sorted(root.glob("rgb_*.png")):
        stamp = int(p.stem.split("_")[1])
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        ref = by_stamp.get(stamp)
        item = {"file": p.name, "stamp_ns": stamp,
                "rgb_sha256_matches_report": ref is not None and hashlib.sha256(rgb.tobytes()).hexdigest() == ref["rgb_sha256"]}
        for prof in ("validation", "compatibility"):
            o = rt.infer("ground", stamp, rgb, None, None, {"rgb": stamp}, profile=prof)
            to_json(o)
            item[prof] = {"candidates": [{k: c[k] for k in ("status", "bbox_xyxy", "confidence", "thermal_support",
                                                            "localization_ready")} for c in o["candidates"]],
                          "thermal_hypothesis_status": o["thermal_hypothesis_status"]}
            if ref is not None:
                item[prof]["rgb_vs_report"] = box_compare(
                    [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in o["candidates"]], ref["rgb_boxes"])
        item["raw_max_rgb_score"] = round(raw_max_score(rt, rgb), 6)
        if ref is not None:
            item["report_old_fusion_v3_reference"] = ref["depth_evidence"]
        out["images"].append(item)
    out["post_stop_thermal_candidate_in_report"] = rep.get("post_stop_thermal_candidate")
    return out


def aerial_section(rt, root):
    cap, rows, checks = read_capture(root, "AERIAL_CANDIDATES_V1.json", 5)
    ref = json.loads((root / "AERIAL_RGB_REPLAY.json").read_text(encoding="utf-8"))
    checks["rgb_replay_source_sha256_match"] = ref["source_sha256"] == sha_file(root / "AERIAL_CANDIDATES_V1.json")
    checks["rgb_replay_model_and_thresholds"] = (ref["model_sha256"] == rt.models["aerial"].sha256
                                                 and ref["confidence"] == .1 and ref["nms_iou"] == .3)
    refs = {r["stamp_ns"]: r for r in ref["samples"]}
    frames, outs = [], {"validation": [], "compatibility": []}
    for r, (rgb, th, d) in rows:
        st = {s: r["stamps_ns"][s] for s in SENSORS}
        for p in outs:
            o = rt.infer("aerial", st["rgb"], rgb, th, d, st, profile=p)
            to_json(o)
            outs[p].append(o)
        o = outs["validation"][-1]
        rr = refs[st["rgb"]]
        ref_rgb = [c["rgb_box"] for c in rr["candidates"] if c["rgb_support"]] + rr["rgb_only_boxes"]
        run_rgb = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in o["candidates"] if c["rgb_support"]]
        # termal adaylar: runtime (V1 hava algoritmasi) <-> aerial_candidates_v2 (bbox_uv dahil -> xyxy dislayan)
        run_t = [c for c in o["candidates"] if c["thermal_candidate"]]
        old_t = rr["candidates"]
        old_xyxy = [[b[0], b[1], b[2] + 1, b[3] + 1] for b in (c["bbox_uv"] for c in old_t)]
        pairs = []
        if run_t and old_t:
            cost = np.array([[1 - iou(c["evidence"]["thermal_bbox_xyxy"], ob) for ob in old_xyxy] for c in run_t])
            ii, jj = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(ii, jj) if cost[i, j] < 1.0]
        matched_run, matched_old = {i for i, _ in pairs}, {j for _, j in pairs}
        cand_rows = []
        for i, j in pairs:
            c, oc = run_t[i], old_t[j]
            same_rgb = (c["rgb_support"] == oc["rgb_support"]) and (
                not c["rgb_support"] or iou(c["bbox_xyxy"], oc["rgb_box"]["xyxy"]) > .99)
            cand_rows.append({
                "old_id": oc["candidate_id"], "runtime_id": c["candidate_id"],
                "thermal_bbox_iou": round(1 - float(cost[i, j]), 4),
                "old_warm_pixels_300_318K": oc["warm_pixels"], "old_valid_depth_pixels": oc["valid_depth_pixels"],
                "old_components": oc["components"],
                "runtime_thermal_pixels_gt_300K": c["evidence"]["thermal_pixels"],
                "runtime_thermal_band_fraction": c["thermal_band_fraction"],
                "old_rgb_support": oc["rgb_support"], "runtime_status": c["status"],
                "old_center_distance_px": None if oc["center_distance_px"] is None else round(oc["center_distance_px"], 3),
                "runtime_center_distance_px": c["evidence"]["center_distance_px"],
                "old_legacy_iou_support": oc["legacy_iou_support"],
                "runtime_depth_valid": c["depth_valid"], "same_rgb_pairing": same_rgb})
        frames.append({
            "file": r["file"], "stamp_ns": st["rgb"], "triplet_sha256": triplet_hash((rgb, th, d)),
            "old_warm_pixels": r["warm_pixels"], "old_raw_components": r["raw_components"],
            "rgb_boxes_vs_AERIAL_RGB_REPLAY": box_compare(run_rgb, ref_rgb),
            "old_counts": {"rgb": rr["rgb_count"], "thermal": rr["thermal_count"], "paired_center15": rr["paired_count"],
                           "paired_legacy_iou030": rr["legacy_iou_count"]},
            "runtime_counts": {"rgb": len(run_rgb), "thermal": len(run_t),
                               "paired": sum(c["status"] == "RGB_THERMAL_MATCHED" for c in o["candidates"]),
                               "statuses": [c["status"] for c in o["candidates"]]},
            "thermal_candidate_pairs": cand_rows,
            "runtime_thermal_without_old": [c["candidate_id"] for k, c in enumerate(run_t) if k not in matched_run],
            "old_thermal_without_runtime": [c["candidate_id"] for k, c in enumerate(old_t) if k not in matched_old],
            "all_pairings_agree": len(pairs) == len(run_t) == len(old_t) and all(x["same_rgb_pairing"] for x in cand_rows)})
    same_prof = all(strip(a)["candidates"] == strip(b)["candidates"] and a["thresholds"] == b["thresholds"]
                    for a, b in zip(outs["validation"], outs["compatibility"]))
    return {"capture_checks": checks, "frames": len(rows), "unique_triplets": len({f["triplet_sha256"] for f in frames}),
            "note": "5 kare ayni goruntunun farkli damgali tekrari; bagimsiz dogruluk ornegi DEGIL.",
            "validation_and_compatibility_identical": same_prof,
            "all_frames_identical_output": all(strip(o) == strip(outs["validation"][0]) for o in outs["validation"]),
            "rgb_agrees_all_frames": all(f["rgb_boxes_vs_AERIAL_RGB_REPLAY"]["within_tolerance"] for f in frames),
            "pairings_agree_all_frames": all(f["all_pairings_agree"] for f in frames),
            "per_frame": frames, "example_output": outs["validation"][0]}


def shadow_section(g_out, a_out, shadow_path):
    """Esra'nin V1 shadow replay ciktisi ile V2 validation profili (ayni kareler) karsilastirmasi."""
    if not shadow_path.exists():
        return {"run": False, "reason": "RUNTIME_SHADOW_REPORT.json yok"}
    sh = json.loads(shadow_path.read_text(encoding="utf-8"))
    keys = ("status", "priority", "bbox_xyxy", "confidence", "rgb_support", "thermal_candidate", "thermal_support",
            "thermal_band_fraction", "valid_depth_fraction", "depth_valid", "localization_ready", "evidence", "reasons")

    def cand(o):
        return [{k: c[k] for k in keys} for c in o["candidates"]]
    g = [cand(r["default"]) for r in sh["ground"]]
    a = [cand(r["runtime"]) for r in sh["aerial"]]
    g_comp_legacy = [len(r["legacy_thermal_boxes"]) for r in sh["ground"]]
    return {"run": True, "shadow_ground_frames": len(g), "shadow_aerial_frames": len(a),
            "ground_validation_equals_v1_shadow": all(x == cand(g_out) for x in g),
            "aerial_validation_equals_v1_shadow": all(x == cand(a_out) for x in a),
            "shadow_legacy_thermal_box_counts": sorted(set(g_comp_legacy)),
            "note": "Kare icerikleri ayni oldugundan V2 validation ciktisinin ilk karesi her shadow karesiyle karsilastirildi (damga/gecikme haric)."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "rescue_ugv/v2_data")
    ap.add_argument("--config", type=Path, default=PKG / "config.json")
    ap.add_argument("--out", type=Path, default=PKG / "reports/REPLAY_V2.json")
    a = ap.parse_args()
    rt = PerceptionRuntime(a.config)
    import onnxruntime as ort
    rep = {"status": None, "data": str(a.data), "readme_sha256": sha_file(a.data / "README.txt"),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "onnxruntime": ort.__version__,
                        "array_backend": pr.BACKEND},
           "model_info": rt.model_info(), "threshold_tuning_on_replay": False, "motion_authorized": False,
           "registration_validated": False, "localization_validated": False}
    rep["ground"] = ground_section(rt, a.data / "stationary_ground")
    rep["motion_event"] = motion_section(rt, a.data / "motion_event")
    rep["aerial"] = aerial_section(rt, a.data / "aerial")
    rep["v1_shadow_reference"] = shadow_section(rep["ground"]["example_outputs"]["validation"],
                                                rep["aerial"]["example_output"],
                                                a.data / "runtime_reference/RUNTIME_SHADOW_REPORT.json")
    rep["ground"].pop("_first_stamp")
    g, m, ar = rep["ground"], rep["motion_event"], rep["aerial"]
    rep["summary"] = {
        "ground_capture_checks_ok": all(v is not False for v in g["capture_checks"].values()),
        "ground_unique_triplets": g["unique_triplets"],
        "ground_identical_output_all_frames": g["all_frames_identical_output_per_profile"],
        "ground_compat_rgb_agrees_old": g["compatibility_rgb_agrees_with_old_all_frames"],
        "ground_compat_thermal_agrees_old": g["compatibility_thermal_agrees_with_old_all_frames"],
        "ground_candidates": {p: g["per_frame"][0][p]["candidate_count"] for p in ("validation", "compatibility")},
        "ground_thermal_hypotheses": g["per_frame"][0]["validation"]["thermal_hypotheses"],
        "ground_stationary_raw_max_rgb_score": g["stationary_raw_max_rgb_score"]["value"],
        "motion_event": [{"file": i["file"], "rgb_hash_ok": i["rgb_sha256_matches_report"],
                          "compat_rgb_vs_report": i["compatibility"].get("rgb_vs_report", {}).get("within_tolerance"),
                          "compat_candidates": i["compatibility"]["candidates"]} for i in m["images"]],
        "aerial_capture_checks_ok": all(v is not False for v in ar["capture_checks"].values()),
        "aerial_rgb_agrees_all_frames": ar["rgb_agrees_all_frames"],
        "aerial_pairings_agree_all_frames": ar["pairings_agree_all_frames"],
        "aerial_profiles_identical": ar["validation_and_compatibility_identical"],
        "v1_shadow": {k: v for k, v in rep["v1_shadow_reference"].items() if k.endswith("shadow")},
    }
    rep["status"] = "REPLAY_V2_COMPLETE"
    rep["limitations"] = [
        "Kara 20 ve hava 5 kare tek bir sahnenin tekrarlari; dogruluk/genelleme kaniti degil.",
        "Hareket aninin ham termal/derinligi yok; o an icin yalnizca RGB yeniden uretildi.",
        "Bagimsiz etiket yok; replay uzerinde esik ayari yapilmadi.",
        "Yerel PC CPU; Gemstone kartinda calistirilmadi.",
        "World/map donusumu, registration ve hareket yetkisi kapsam disi; tum bayraklar false."]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(rep["summary"], indent=1, ensure_ascii=False))
    print(rep["status"], a.out)


if __name__ == "__main__":
    main()
