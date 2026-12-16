#!/usr/bin/env python3
"""Runtime V2 tutarlilik regresyonu -> reports/REGRESSION.json

Test seti yalnizca okunur, esik secimi YAPILMAZ.
  Kara (dataset_kara_v4/test_yeni, 456 goruntu, 330 kutu):
    A) profile="compatibility" (0.50/0.45 + fusion_v3): RGB -> 219/82/111 ve RGB+termal kabul -> 219/59/111 bekleniyor
       (V1 regresyonunda Esra kurali runtime disinda uygulanarak elde edilen sayilar). Ayrica her kutuda runtime'in
       derinlik kaniti (statu + metrikler) fusion_v3.evidence_v3 ile ayni olmali.
    B) profile="validation" (varsayilan, 0.50/0.30, termal bant orani >= 0.20): sonuclar_v4.json kara_fuzyon ile ayni.
  Hava (dataset_hava_v4/test_yeni, 133 goruntu): mevcut koddan birebir uretilen adaylarla kare bazli karsilastirma ve
    mevcut kodun hava fuzyon metriklerinin yeniden uretimi (V1 ile ayni kontrol).
  V1 esitligi (--v1 verilirse): validation profili, V1 paketiyle her karede ayni adaylari uretmeli (V2 ek alanlari haric).
  NumPy yedegi: BACKEND="numpy" ile tum kara (iki profil) ve hava karelerinde cikti SciPy ile ayni olmali.

Calistirma: python tools/regression.py --arzu-v4 ~/rescue_ugv/arzu_v4 --arzu-v3 ~/rescue_ugv/arzu_v3_hava \
                --v1 ~/rescue_ugv/perception_runtime_v1
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
import perception_runtime as pr  # noqa: E402
from perception_runtime import (PerceptionRuntime, load_depth_png_mm_as_m, load_rgb_png,  # noqa: E402
                                load_thermal_png_centikelvin, to_json)

V2_ONLY_TOP = ("schema_version", "profile", "array_backend", "thermal_hypothesis_status", "thermal_hypothesis_count",
               "thermal_hypotheses", "latency_ms")
LEGACY_KEYS = ("warm_pixels_in_box", "warm_box_fraction", "valid_warm_depth_fraction", "depth_median_m", "depth_spread_m",
               "global_spread_flag", "neighbor_pairs", "local_continuity", "local_pixel_coverage")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def frame(item):
    rgb = load_rgb_png(item["path"])
    th = load_thermal_png_centikelvin(item["thermal"])
    d = load_depth_png_mm_as_m(item["depth"]) if item["depth"] is not None and Path(item["depth"]).exists() else None
    s = 1_000_000_000
    stamps = {"rgb": s, "thermal": s}
    if d is not None:
        stamps["depth"] = s
    return rgb, th, d, s, stamps, item["path"].name


def comparable(out, v2=True):
    o = {k: v for k, v in out.items() if not (k in V2_ONLY_TOP or (not v2 and k == "latency_ms"))}
    o["thresholds"] = {k: v for k, v in o["thresholds"].items() if k != "fusion"}
    return o


def strip_latency(out):
    return {k: v for k, v in out.items() if k not in ("latency_ms", "array_backend")}


def _r(x):
    return None if x is None else (round(float(x), 4) if isinstance(x, float) else x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arzu-v4", type=Path, default=Path.home() / "rescue_ugv/arzu_v4")
    ap.add_argument("--arzu-v3", type=Path, default=Path.home() / "rescue_ugv/arzu_v3_hava")
    ap.add_argument("--v1", type=Path, default=None, help="perception_runtime_v1 klasoru (V1 esitlik kontrolu icin)")
    ap.add_argument("--config", type=Path, default=PKG / "config.json")
    ap.add_argument("--out", type=Path, default=PKG / "reports/REGRESSION.json")
    a = ap.parse_args()
    os.environ.setdefault("RESCUE_V3_PROJECT", str(a.arzu_v3))
    sys.path.insert(0, str(a.arzu_v4 / "tools"))
    import evaluate as ev3                      # Arzu V4 teslimi, degistirilmeden
    import evaluate_v4 as ev4
    from aerial_verify import pair_one_to_one as orig_pair
    from edge_pipeline import OnnxVictimModel
    from labels import iou
    from PIL import Image
    from v4_data import load_aerial, load_ground, read_depth_m, read_thermal_k, thermal_candidates_from
    spec = importlib.util.spec_from_file_location("fusion_v3_esra", HERE / "reference/fusion_v3_esra.py")
    esra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(esra)

    rt1 = None
    if a.v1 is not None:
        spec1 = importlib.util.spec_from_file_location("perception_runtime_v1", a.v1 / "perception_runtime.py")
        pr1 = importlib.util.module_from_spec(spec1)
        spec1.loader.exec_module(pr1)
        rt1 = pr1.PerceptionRuntime(a.v1 / "config.json")

    stored = json.loads((a.arzu_v4 / "reports/sonuclar_v4.json").read_text(encoding="utf-8"))
    rt = PerceptionRuntime(a.config)
    base_cfg = rt.cfg
    vcfg = rt.profile_cfg["validation"]["ground"]
    out = {"status": None, "runtime_config": str(a.config), "model_info": rt.model_info(),
           "array_backend_default": pr.BACKEND,
           "test_set_used_for_threshold_selection": False, "motion_authorized": False,
           "registration_validated": False, "checks": {}}
    checks = out["checks"]

    def run_both_backends(*args, **kw):
        ref = rt.infer(*args, **kw)
        saved = pr.BACKEND
        pr.BACKEND = "numpy"
        try:
            alt = rt.infer(*args, **kw)
        finally:
            pr.BACKEND = saved
        return ref, strip_latency(ref) == strip_latency(alt)

    # ======================= KARA
    items = load_ground(a.arzu_v4 / "dataset_kara_v4", "test_yeni")
    n_gt = sum(len(it["gt"]) for it in items)
    orig = OnnxVictimModel(a.arzu_v4 / "models/v4_kara_320.onnx", 320, threads=2)
    box_mismatch_a = box_mismatch_b = legacy_mismatch = legacy_boxes = 0
    legacy_examples, legacy_statuses = [], {}
    rgb_a, acc_a = [0, 0, 0], [0, 0, 0]
    units, statuses = [], {}
    v1_diff, backend_diff, hyp_frames = [], [], 0
    for it in items:
        rgb, th, d, s, stamps, n = frame(it)
        with Image.open(it["path"]) as im:
            img = im.convert("RGB")
        ref_a = orig(img, 0.50, 0.45)
        ref_b = orig(img, vcfg["rgb"]["conf"], vcfg["rgb"]["nms_iou"])
        # A) compatibility
        ra, same_a = run_both_backends("ground", s, rgb, th, d, stamps, profile="compatibility")
        da = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in ra["candidates"]]
        if sorted((round(x["confidence"], 4), tuple(round(v, 2) for v in x["xyxy"])) for x in ref_a) != \
                sorted((x["confidence"], tuple(x["xyxy"])) for x in da):
            box_mismatch_a += 1
        flags, fn, _ = ev3.match(da, it["gt"])
        t = sum(f[1] for f in flags)
        rgb_a = [rgb_a[0] + t, rgb_a[1] + len(flags) - t, rgb_a[2] + fn]
        kept = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in ra["candidates"]
                if c["status"] == "RGB_THERMAL_CANDIDATE"]
        flags, fn, _ = ev3.match(kept, it["gt"])
        t = sum(f[1] for f in flags)
        acc_a = [acc_a[0] + t, acc_a[1] + len(flags) - t, acc_a[2] + fn]
        # fusion_v3 kutu kaniti: ayni ham kutular uzerinde referans fonksiyon
        evd = esra.evidence_v3(d, th, ref_a)["candidates"]
        by_key = {(c["confidence"], tuple(c["bbox_xyxy"])): c for c in ra["candidates"]}
        for b, r in zip(ref_a, evd):
            legacy_boxes += 1
            c = by_key.get((round(b["confidence"], 4), tuple(round(v, 2) for v in b["xyxy"])))
            dep = c["evidence"]["depth_evidence"] if c else None
            legacy_statuses[r["status"]] = legacy_statuses.get(r["status"], 0) + 1
            exp_acc = r["warm_pixels_in_box"] >= 12 and r["warm_box_fraction"] >= .03
            ok = (c is not None and dep is not None and dep["status"] == r["status"]
                  and all(_r(dep.get(k)) == _r(r.get(k)) for k in LEGACY_KEYS)
                  and (c["status"] == "RGB_THERMAL_CANDIDATE") == exp_acc
                  and c["localization_ready"] == (r["status"] == "RGB_THERMAL_DEPTH_CANDIDATE"))
            if not ok:
                legacy_mismatch += 1
                if len(legacy_examples) < 5:
                    legacy_examples.append({"image": n, "reference": r, "runtime": dep})
        # B) validation (varsayilan)
        rb, same_b = run_both_backends("ground", s, rgb, th, d, stamps)
        if not (same_a and same_b):
            backend_diff.append(n)
        hyp_frames += bool(rb["thermal_hypothesis_count"])
        cands = rb["candidates"]
        if sorted((round(x["confidence"], 4), tuple(round(v, 2) for v in x["xyxy"])) for x in ref_b) != \
                sorted((c["confidence"], tuple(c["bbox_xyxy"])) for c in cands):
            box_mismatch_b += 1
        if rt1 is not None and comparable(rb) != comparable(rt1.infer("ground", s, rgb, th, d, stamps), v2=False):
            v1_diff.append(n)
        used = set()
        for c in sorted(cands, key=lambda c: -c["confidence"]):
            best, bj = 0.0, -1
            for j, g in enumerate(it["gt"]):
                if j not in used:
                    v = iou(c["bbox_xyxy"], g)
                    if v > best:
                        best, bj = v, j
            ok = best >= 0.5
            if ok:
                used.add(bj)
            units.append((ok, c["thermal_support"], c["localization_ready"]))
            statuses[c["status"]] = statuses.get(c["status"], 0) + 1

    def keep_counts(keep):
        tp = sum(1 for u, k in zip(units, keep) if u[0] and k)
        fp = sum(1 for u, k in zip(units, keep) if not u[0] and k)
        return prf(tp, fp, n_gt - tp)

    exp_a_rgb, exp_a_t = (219, 82, 111), (219, 59, 111)
    got_a, got_t = prf(*rgb_a), prf(*acc_a)
    checks["ground_A_compatibility_rgb_050_045"] = {
        "expected_tp_fp_fn": exp_a_rgb, "runtime": got_a, "match": (got_a["tp"], got_a["fp"], got_a["fn"]) == exp_a_rgb,
        "frames_box_mismatch_vs_edge_pipeline": box_mismatch_a,
        "source": "Esra rescue_v4_compare / sonuclar_v4.json kara_karsilastirma"}
    checks["ground_A_compatibility_rgb_thermal_acceptance"] = {
        "expected_tp_fp_fn": exp_a_t, "runtime_status_RGB_THERMAL_CANDIDATE": got_t,
        "match": (got_t["tp"], got_t["fp"], got_t["fn"]) == exp_a_t,
        "note": "V1'de Esra kurali runtime disinda uygulanarak bulunan 219/59/111, V2'de profile='compatibility' ile runtime icinde."}
    checks["ground_A_compatibility_depth_evidence_vs_fusion_v3"] = {
        "boxes": legacy_boxes, "boxes_with_difference": legacy_mismatch, "match": legacy_mismatch == 0,
        "reference_statuses": legacy_statuses, "difference_examples": legacy_examples,
        "compared": "statu, " + ", ".join(LEGACY_KEYS) + " (4 hane), RGB+termal kabul ve localization_ready"}
    sm = stored["kara_fuzyon"]["modlar"]
    expect_b = {"RGB": sm["yalniz_RGB"], "RGB+Termal": sm["RGB+Termal"], "RGB+Termal+Derinlik": sm["RGB+Termal+Derinlik"]}
    got_b = {"RGB": keep_counts([True] * len(units)),
             "RGB+Termal": keep_counts([u[1] is True for u in units]),
             "RGB+Termal+Derinlik": keep_counts([u[1] is True and u[2] for u in units])}
    checks["ground_B_validation_default"] = {
        "conf": vcfg["rgb"]["conf"], "nms_iou": vcfg["rgb"]["nms_iou"],
        "frames_box_mismatch_vs_edge_pipeline": box_mismatch_b,
        "modes": {m: {"expected_sonuclar_v4": {k: expect_b[m][k] for k in ("tp", "fp", "fn", "f1")},
                      "runtime": got_b[m],
                      "match": all(got_b[m][k] == expect_b[m][k] for k in ("tp", "fp", "fn"))} for m in got_b},
        "runtime_candidate_statuses": statuses,
        "match": all(all(got_b[m][k] == expect_b[m][k] for k in ("tp", "fp", "fn")) for m in got_b),
        "note": ("Runtime adaylari silmez: RGB+Termal ve RGB+Termal+Derinlik satirlari, thermal_support ve "
                 "localization_ready alanlarina gore filtrelenmis gorunumdur; aday havuzu RGB satiridir.")}
    checks["ground_thermal_hypothesis_channel_info"] = {
        "frames_with_THERMAL_DEPTH_HYPOTHESIS": hyp_frames, "frames": len(items),
        "note": "Yalnizca bilgi: hipotez kanali ayri listededir, yukaridaki sayimlara girmez. Esik secimi yapilmadi."}
    print("ground", json.dumps({k: v.get("match") for k, v in checks.items()}), flush=True)

    # ======================= HAVA
    aitems = load_aerial(a.arzu_v4 / "dataset_hava_v4", "test_yeni")
    aorig = OnnxVictimModel(a.arzu_v3 / "models/hava_yolo11n_640.onnx", 640, threads=2)
    acfg = base_cfg["aerial"]
    diff_frames, n_cands, n_status, prof_diff = [], 0, {}, []
    for it in aitems:
        rgb, th, d, s, stamps, n = frame(it)
        res, same = run_both_backends("aerial", s, rgb, th, d, stamps)
        if not same:
            backend_diff.append(n)
        rc = rt.infer("aerial", s, rgb, th, d, stamps, profile="compatibility")
        if strip_latency(res)["candidates"] != strip_latency(rc)["candidates"]:
            prof_diff.append(n)
        if rt1 is not None and comparable(res) != comparable(rt1.infer("aerial", s, rgb, th, d, stamps), v2=False):
            v1_diff.append(n)
        with Image.open(it["path"]) as im:
            dets = aorig(im.convert("RGB"), acfg["rgb"]["conf"], acfg["rgb"]["nms_iou"])
        T, D = read_thermal_k(it["thermal"]), read_depth_m(it["depth"])
        cands = thermal_candidates_from(T)
        pairs = orig_pair(cands, dets)
        ref = []
        for i, c in enumerate(cands):
            dd = dets[pairs[i]] if i in pairs else None
            ref.append(("RGB_THERMAL_MATCHED" if dd else "THERMAL_ONLY_CANDIDATE",
                        round(dd["confidence"], 4) if dd else None,
                        round(c["human_band_frac"], 4), ev4.aerial_depth_ok(c, D)))
        used = set(pairs.values())
        ref += [("RGB_ONLY_CANDIDATE", round(dd["confidence"], 4), None, None) for j, dd in enumerate(dets) if j not in used]
        got = [(c["status"], c["confidence"], c["thermal_band_fraction"], c["depth_valid"]) for c in res["candidates"]]
        key = lambda x: (x[0], -1 if x[1] is None else x[1], -1 if x[2] is None else x[2], str(x[3]))  # noqa: E731
        if sorted(ref, key=key) != sorted(got, key=key):
            diff_frames.append(n)
        n_cands += len(got)
        for c in res["candidates"]:
            n_status[c["status"]] = n_status.get(c["status"], 0) + 1
        to_json(res)
    checks["aerial_runtime_vs_existing_code_per_frame"] = {
        "frames": len(aitems), "candidates": n_cands, "statuses": n_status,
        "frames_with_difference": len(diff_frames), "difference_examples": diff_frames[:10],
        "match": not diff_frames,
        "compared": "durum, RGB guveni, termal insan bandi orani, derinlik denetimi (aday basina)"}
    checks["aerial_profiles_identical"] = {
        "frames": len(aitems), "frames_with_difference": len(prof_diff), "match": not prof_diff,
        "note": "Compatibility profili yalnizca kara tarafini degistirir."}
    runner = ev3.Runner(a.arzu_v3 / "models/hava_yolo11n_640.onnx", 640)
    raw = [runner.raw(it["path"]) for it in aitems]
    rep = ev4.aerial_fusion_eval(aitems, raw, True, orig_pair)
    st = stored["hava_fuzyon"]["testler"]["yeni_test"]["birebir"]
    am = {m: {"stored": {k: st[m][k] for k in ("tp", "fp", "fn")}, "reproduced": {k: rep[m][k] for k in ("tp", "fp", "fn")},
              "match": all(st[m][k] == rep[m][k] for k in ("tp", "fp", "fn"))} for m in st}
    checks["aerial_existing_metrics_reproduced"] = {
        "modes": am, "match": all(m["match"] for m in am.values()),
        "note": ("Metrikler mevcut degerlendirme koduyla uretilir; runtime'in ayni kareler icin ayni adaylari "
                 "urettigi yukaridaki kare bazli kontrolde dogrulanir.")}

    # ======================= V1 esitligi ve NumPy yedegi
    checks["validation_profile_equals_v1"] = (
        {"run": False, "match": None, "reason": "--v1 verilmedi"} if rt1 is None else
        {"run": True, "v1_package": str(a.v1), "frames": len(items) + len(aitems), "frames_with_difference": len(v1_diff),
         "difference_examples": v1_diff[:10], "match": not v1_diff,
         "compared": "V2 ek alanlari (profile, array_backend, thermal_hypothesis*, thresholds.fusion, latency, schema_version) haric tum cikti"})
    checks["numpy_backend_equals_scipy"] = {
        "frames": len(items) * 2 + len(aitems), "frames_with_difference": len(backend_diff),
        "difference_examples": backend_diff[:10], "match": not backend_diff,
        "compared": "kara validation + compatibility, hava validation; latency haric tum cikti"}

    all_match = all(v.get("match") is not False for v in checks.values())
    out["status"] = "REGRESSION_MATCH" if all_match else "REGRESSION_DIFFERENCES_FOUND"
    out["limitations"] = [
        "Simulasyon etiketleri termal banttan turetilir: termal fuzyon lehine yanlilik olabilir.",
        "Yerel PC CPU; Gemstone kartinda calistirilmadi.",
        "Ayni boyut ve zaman damgasi geometrik kayit kaniti degildir; registration_validated=false."]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v.get("match") for k, v in checks.items()}))
    print(out["status"], a.out, flush=True)


if __name__ == "__main__":
    main()
