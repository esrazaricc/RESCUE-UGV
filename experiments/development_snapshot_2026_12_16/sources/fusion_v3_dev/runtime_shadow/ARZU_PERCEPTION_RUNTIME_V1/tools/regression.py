#!/usr/bin/env python3
"""Runtime tutarlilik regresyonu -> reports/REGRESSION.json

Mevcut sonuclarla karsilastirma (test seti yalnizca okunur, esik secimi YAPILMAZ):
  Kara (dataset_kara_v4/test_yeni, 456 goruntu, 330 kutu):
    A) 0.50/0.45 (Esra karsilastirma ayari): runtime RGB -> 219/82/111 bekleniyor; Esra fusion_v3 termal kurali
       (300-318 K, >=12 piksel ve >=%3) runtime kutularina uygulanip yeniden eslestirildiginde -> 219/59/111 bekleniyor.
    B) Runtime varsayilani (val esikleri 0.50/0.30, termal bant orani >=0.20): sonuclar_v4.json kara_fuzyon ile ayni
       sayim yontemi (dogru/yanlis tam RGB ciktisinda bir kez belirlenir).
  Hava (dataset_hava_v4/test_yeni, 133 goruntu):
    Her karede runtime adaylari, mevcut koddan (edge_pipeline + v4_data.thermal_candidates_from (cv2) +
    aerial_verify.pair_one_to_one + evaluate_v4.aerial_depth_ok) birebir uretilen adaylarla karsilastirilir.
    Mevcut kodun hava fuzyon metrikleri yeniden uretilip sonuclar_v4.json ile karsilastirilir.

Calistirma: python tools/regression.py --arzu-v4 ~/rescue_ugv/arzu_v4 --arzu-v3 ~/rescue_ugv/arzu_v3_hava
"""
import argparse
import copy
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
from perception_runtime import (PerceptionRuntime, load_depth_png_mm_as_m, load_rgb_png,  # noqa: E402
                                load_thermal_png_centikelvin, to_json)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def frame(item, src):
    n = item["path"].name
    rgb = load_rgb_png(item["path"])
    th = load_thermal_png_centikelvin(item["thermal"])
    d = load_depth_png_mm_as_m(item["depth"]) if item["depth"] is not None and Path(item["depth"]).exists() else None
    s = 1_000_000_000
    stamps = {"rgb": s, "thermal": s}
    if d is not None:
        stamps["depth"] = s
    return rgb, th, d, s, stamps, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arzu-v4", type=Path, default=Path.home() / "rescue_ugv/arzu_v4")
    ap.add_argument("--arzu-v3", type=Path, default=Path.home() / "rescue_ugv/arzu_v3_hava")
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
    from v4_data import load_aerial, load_ground, read_depth_m, read_thermal_k, thermal_candidates_from
    spec = importlib.util.spec_from_file_location("fusion_v3_esra", HERE / "reference/fusion_v3_esra.py")
    esra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(esra)

    stored = json.loads((a.arzu_v4 / "reports/sonuclar_v4.json").read_text(encoding="utf-8"))
    base_cfg = json.loads(a.config.read_text(encoding="utf-8"))
    for s in ("ground", "aerial"):
        p = Path(base_cfg[s]["model"]["path"])
        base_cfg[s]["model"]["path"] = str(p if p.is_absolute() else (a.config.parent / p).resolve())
    rt = PerceptionRuntime(base_cfg)
    cfg_a = copy.deepcopy(base_cfg)
    cfg_a["ground"]["rgb"].update(conf=0.50, nms_iou=0.45)
    rt_a = PerceptionRuntime(cfg_a, sources=("ground",))
    out = {"status": None, "runtime_config": str(a.config), "model_info": rt.model_info(),
           "test_set_used_for_threshold_selection": False, "motion_authorized": False,
           "registration_validated": False, "checks": {}}
    checks = out["checks"]

    # ======================= KARA
    items = load_ground(a.arzu_v4 / "dataset_kara_v4", "test_yeni")
    n_gt = sum(len(it["gt"]) for it in items)
    orig = OnnxVictimModel(a.arzu_v4 / "models/v4_kara_320.onnx", 320, threads=2)
    box_mismatch_a = box_mismatch_b = 0
    rgb_a, esra_t = [0, 0, 0], [0, 0, 0]
    units = []   # (true, thermal_support, localization_ready)
    statuses = {}
    for it in items:
        rgb, th, d, s, stamps, n = frame(it, "ground")
        from PIL import Image
        with Image.open(it["path"]) as im:
            img = im.convert("RGB")
        ref_a = orig(img, 0.50, 0.45)
        ref_b = orig(img, base_cfg["ground"]["rgb"]["conf"], base_cfg["ground"]["rgb"]["nms_iou"])
        # A) 0.50/0.45
        ra = rt_a.infer("ground", s, rgb, th, d, stamps)
        da = [{"xyxy": c["bbox_xyxy"], "confidence": c["confidence"]} for c in ra["candidates"]]
        if sorted((round(x["confidence"], 4), tuple(round(v, 2) for v in x["xyxy"])) for x in ref_a) != \
                sorted((x["confidence"], tuple(x["xyxy"])) for x in da):
            box_mismatch_a += 1
        flags, fn, _ = ev3.match(da, it["gt"])
        t = sum(f[1] for f in flags)
        rgb_a = [rgb_a[0] + t, rgb_a[1] + len(flags) - t, rgb_a[2] + fn]
        evd = esra.evidence_v3(d, th, da)
        kept = [b for b, r in zip(da, evd["candidates"]) if r["warm_pixels_in_box"] >= 12 and r["warm_box_fraction"] >= .03]
        flags, fn, _ = ev3.match(kept, it["gt"])
        t = sum(f[1] for f in flags)
        esra_t = [esra_t[0] + t, esra_t[1] + len(flags) - t, esra_t[2] + fn]
        # B) varsayilan
        rb = rt.infer("ground", s, rgb, th, d, stamps)
        cands = rb["candidates"]
        if sorted((round(x["confidence"], 4), tuple(round(v, 2) for v in x["xyxy"])) for x in ref_b) != \
                sorted((c["confidence"], tuple(c["bbox_xyxy"])) for c in cands):
            box_mismatch_b += 1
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

    exp_a_rgb = (219, 82, 111)
    exp_a_t = (219, 59, 111)
    got_a = prf(*rgb_a)
    got_t = prf(*esra_t)
    checks["ground_A_rgb_050_045"] = {"expected_tp_fp_fn": exp_a_rgb, "runtime": got_a,
                                      "match": (got_a["tp"], got_a["fp"], got_a["fn"]) == exp_a_rgb,
                                      "frames_box_mismatch_vs_edge_pipeline": box_mismatch_a,
                                      "source": "Esra rescue_v4_compare / sonuclar_v4.json kara_karsilastirma"}
    checks["ground_A_esra_thermal_rule_050_045"] = {
        "expected_tp_fp_fn": exp_a_t, "runtime_boxes_with_esra_rule": got_t,
        "match": (got_t["tp"], got_t["fp"], got_t["fn"]) == exp_a_t,
        "note": ("Karsilastirma amacli: Esra fusion_v3 (origin e53bcb4) 300-318 K, >=12 piksel, >=%3. "
                 "Bu esikler val'de secilmedigi icin runtime varsayilani degildir.")}
    sm = stored["kara_fuzyon"]["modlar"]
    expect_b = {"RGB": sm["yalniz_RGB"], "RGB+Termal": sm["RGB+Termal"], "RGB+Termal+Derinlik": sm["RGB+Termal+Derinlik"]}
    got_b = {"RGB": keep_counts([True] * len(units)),
             "RGB+Termal": keep_counts([u[1] is True for u in units]),
             "RGB+Termal+Derinlik": keep_counts([u[1] is True and u[2] for u in units])}
    checks["ground_B_runtime_default_val_thresholds"] = {
        "conf": base_cfg["ground"]["rgb"]["conf"], "nms_iou": base_cfg["ground"]["rgb"]["nms_iou"],
        "frames_box_mismatch_vs_edge_pipeline": box_mismatch_b,
        "modes": {m: {"expected_sonuclar_v4": {k: expect_b[m][k] for k in ("tp", "fp", "fn", "f1")},
                      "runtime": got_b[m],
                      "match": all(got_b[m][k] == expect_b[m][k] for k in ("tp", "fp", "fn"))} for m in got_b},
        "runtime_candidate_statuses": statuses,
        "note": ("Runtime adaylari silmez: RGB+Termal ve RGB+Termal+Derinlik satirlari, thermal_support ve "
                 "localization_ready alanlarina gore filtrelenmis gorunumdur; aday havuzu RGB satiridir.")}
    print("ground", json.dumps({k: v.get("match") for k, v in checks.items()}), flush=True)

    # ======================= HAVA
    aitems = load_aerial(a.arzu_v4 / "dataset_hava_v4", "test_yeni")
    aorig = OnnxVictimModel(a.arzu_v3 / "models/hava_yolo11n_640.onnx", 640, threads=2)
    acfg = base_cfg["aerial"]
    diff_frames, n_cands, n_status = [], 0, {}
    for it in aitems:
        rgb, th, d, s, stamps, n = frame(it, "aerial")
        res = rt.infer("aerial", s, rgb, th, d, stamps)
        from PIL import Image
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
        key = lambda x: (x[0], -1 if x[1] is None else x[1], -1 if x[2] is None else x[2], str(x[3]))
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
    # mevcut kodla hava fuzyon metriklerinin yeniden uretimi
    runner = ev3.Runner(a.arzu_v3 / "models/hava_yolo11n_640.onnx", 640)
    raw = [runner.raw(it["path"]) for it in aitems]
    rep = ev4.aerial_fusion_eval(aitems, raw, True, orig_pair)
    st = stored["hava_fuzyon"]["testler"]["yeni_test"]["birebir"]
    checks["aerial_existing_metrics_reproduced"] = {
        "modes": {m: {"stored": {k: st[m][k] for k in ("tp", "fp", "fn")}, "reproduced": {k: rep[m][k] for k in ("tp", "fp", "fn")},
                      "match": all(st[m][k] == rep[m][k] for k in ("tp", "fp", "fn"))} for m in st},
        "note": ("Metrikler mevcut degerlendirme koduyla (belirsiz/sabit kazazede bolgeleri eslestirmeden once cikarilarak) "
                 "uretilir; runtime'in ayni kareler icin ayni adaylari urettigi yukaridaki kare bazli kontrolde dogrulanir.")}
    checks["aerial_5_frame_live_replay"] = {
        "run": False, "reason": "5 karelik hava capture (AERIAL_CANDIDATES_V1.json + frame_*.npz) bu bilgisayarda ve GitHub'da bulunamadi."}
    all_match = all(v.get("match", True) for k, v in checks.items() if k != "ground_B_runtime_default_val_thresholds") and \
        all(m["match"] for m in checks["ground_B_runtime_default_val_thresholds"]["modes"].values()) and \
        all(m["match"] for m in checks["aerial_existing_metrics_reproduced"]["modes"].values())
    out["status"] = "REGRESSION_MATCH" if all_match else "REGRESSION_DIFFERENCES_FOUND"
    out["limitations"] = [
        "Simulasyon etiketleri termal banttan turetilir: termal fuzyon lehine yanlilik olabilir.",
        "Yerel PC CPU; Gemstone kartinda calistirilmadi.",
        "Hava 5 karelik canli replay calistirilmadi (kayit yok).",
        "Ayni boyut ve zaman damgasi geometrik kayit kaniti degildir; registration_validated=false."]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(out["status"], a.out, flush=True)


if __name__ == "__main__":
    main()
