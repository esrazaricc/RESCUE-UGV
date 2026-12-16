#!/usr/bin/env python3
"""V4 değerlendirmesi -> reports/sonuclar_v4.json

Kart hattı: ONNX Runtime CPU 2 thread, letterbox 114, ham [1,5,N], açgözlü NMS, en fazla 20 kutu, eşleşme IoU >= 0.5.
Süreler bu PC'nin CPU'sunda ölçülmüştür; Gemstone ölçümü DEĞİLDİR.

1) Aynı eşiklerde karşılaştırma (kara): V2, V3, V4 x {0.55/0.30, 0.50/0.45, 0.65/0.45} x {eski test, yeni test}.
   Ayrı tablo: her modelin DOĞRULAMA setinde seçilmiş eşikleri (V2: V2 teslimindeki val seçimi 0.55/0.30; V3: V3 val
   seçimi; V4: dataset_v4_egitim/val ızgarası). Test setinde eşik optimizasyonu YAPILMAZ.
2) Kara füzyonu (V4, val eşikleriyle; yeni test, termal+derinlik yalnız yeni toplamada kayıtlı):
   Yalnız RGB | RGB+Termal | RGB+Termal+Derinlik. Füzyon parametreleri yeni val'de seçilir.
3) Hava füzyonu (mevcut 640 FP32 modeli, eşikleri 0.10/0.30): Yalnız RGB | RGB+T katı | RGB+T+D katı |
   yumuşak (RGB+T+D önceliklendirme, aday silinmez). Birebir (Macar) ve eski açgözlü eşleştirme karşılaştırması.
   Eski hava testinde derinlik kaydı yok: orada D içeren satırlar yok.
4) Hava düşük maliyet alternatifleri (aerial_alt.py, ayrı süreçler): doğruluk, boyut, RAM, medyan/P95 süre,
   kare başına toplam maliyet; hedefler (640 FP32'ye göre): recall kaybı <= 2 puan, mAP50 kaybı <= 3 puan,
   toplam süre >= %30 azalma.
"""
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from aerial_alt import ALTS
from aerial_verify import RADIUS_PX, center, pair_one_to_one
from edge_pipeline import boxes
from evaluate import Runner, ap_at, counts, drop_ignored, match
from paths import ROOT, V2_PROJECT, V3_PROJECT
from v4_data import (AERIAL_TESTS, GROUND_TESTS, HUMAN_BAND, load_aerial, load_ground, read_depth_m, read_thermal_k,
                     thermal_candidates_from)

PY = sys.executable
GFX = 160 / math.tan(1.3962634 / 2)          # yer kamerası odak uzaklığı (piksel)
AFX = 554.26                                  # hava kamerası odak uzaklığı (piksel)
GROUND_MODELS = {
    "V2": V2_PROJECT / "models/new_v2/victim_yolo11n_320.onnx",
    "V3": V3_PROJECT / "models/v3_kara_320.onnx",
    "V4": ROOT / "models/v4_kara_320.onnx",
}
PAIRS = [(0.55, 0.30, "V2 eşiği"), (0.50, 0.45, "V3 eşiği"), (0.65, 0.45, "füzyon sistemi karşılaştırma ayarı")]
CONF_GRID = [round(c, 2) for c in np.arange(0.10, 0.951, 0.05)]
IOU_GRID = [0.3, 0.45, 0.6, 0.7]
LIMB = ("yalniz_bas", "yalniz_kol_yan", "yalniz_bacak", "yalniz_ust_govde_bas")
T_GRID = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
D_GRID = [0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
A_TH = 0.10, 0.30                             # mevcut hava modeli eşikleri (V3 val'de seçildi)


def neg_category(nt):
    if not nt or not nt.startswith("benzer_nesne_"):
        return "enkaz_veya_genel" if nt else None
    k = nt[len("benzer_nesne_"):]
    if k.endswith("_sicak") or k == "sicak_kutu":
        return "sicak_cansiz_nesne"
    if k.startswith("rulo_hali"):
        return "rulo_hali"
    if k.startswith("kukla"):
        return "manken"
    if k.startswith("enkaz_insan"):
        return "insan_bicimli_enkaz"
    return "diger_benzer_nesne"


def pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return round(p, 4), round(r, 4), round(2 * p * r / (p + r), 4) if p + r else 0.0


# ================================================================ 1) aynı eşikte karşılaştırma
def focus(dets, items):
    """İstenen odak kırılımı: insana benzeyen nesnelere bakan negatif görüntülerde FP; tozlu ve yalnız uzvu görünen
    kazazedelerde recall."""
    neg = defaultdict(lambda: [0, 0, 0])            # kategori -> [görüntü, FP'li görüntü, FP sayısı]
    rec = defaultdict(lambda: [0, 0])               # grup -> [bulunan, toplam]
    for d, it in zip(dets, items):
        if not it["gt"]:
            cat = neg_category(it["meta"].get("negative_type"))
            if cat:
                neg[cat][0] += 1
                neg[cat][1] += bool(d)
                neg[cat][2] += len(d)
            continue
        _, _, hit = match(d, it["gt"])
        for h, b in zip(hit, it["gt_meta"]):
            groups = []
            if b.get("clothing") == "toz" or "_toz" in (b.get("kind") or ""):
                groups.append("tozlu_kiyafet")
            if b.get("visible_region") in LIMB:
                groups += ["yalniz_uzuv_gorunen", b["visible_region"]]
            for g in groups:
                rec[g][0] += h
                rec[g][1] += 1
    return {"negatif_fp": {k: {"goruntu": v[0], "fp_olan_goruntu": v[1], "fp": v[2],
                               "fp_goruntu_orani": round(v[1] / v[0], 4) if v[0] else None} for k, v in sorted(neg.items())},
            "odak_recall": {k: {"bulunan": v[0], "toplam": v[1], "recall": round(v[0] / v[1], 4) if v[1] else None}
                       for k, v in sorted(rec.items())}}


def select_thresholds(raws, items):
    grid = []
    for c in CONF_GRID:
        for u in IOU_GRID:
            m = counts([drop_ignored(boxes(r, mt, c, u), it) for (r, mt), it in zip(raws, items)],
                       [it["gt"] for it in items])
            grid.append({"conf": c, "nms_iou": u, **m})
    best = max(grid, key=lambda g: (g["f1"], g["precision"], g["conf"]))
    return best["conf"], best["nms_iou"], best


def ground_compare(res):
    v4_val = load_ground(ROOT / "dataset_v4_egitim", "val")
    tests = {k: load_ground(*v) for k, v in GROUND_TESTS.items()}
    v3card = json.loads((V3_PROJECT / "models/v3_kara_320.json").read_text())["secilen_esikler"]
    valopt = {"V2": (0.55, 0.30, "V2 teslimi: V2 val ızgarası (değiştirilmedi)"),
              "V3": (v3card["conf"], v3card["nms_iou"], "V3 teslimi: V3 val ızgarası (değiştirilmedi)")}
    out = {"esik_ciftleri": [{"conf": c, "nms": u, "ad": n} for c, u, n in PAIRS], "ayni_esik": {}, "val_optimum": {},
           "test_goruntu": {k: len(v) for k, v in tests.items()}}
    raws_all = {}
    for name, onnx in GROUND_MODELS.items():
        run = Runner(onnx, 320)
        if name == "V4":
            vr = [run.raw(it["path"])[:2] for it in v4_val]
            c, u, best = select_thresholds(vr, v4_val)
            valopt["V4"] = (c, u, f"V4: dataset_v4_egitim/val ızgarası ({len(v4_val)} görüntü), en yüksek F1")
            out["v4_val_secimi"] = best
            card = ROOT / "models/v4_kara_320.json"
            cd = json.loads(card.read_text())
            cd["secilen_esikler"] = {"conf": c, "nms_iou": u, "kaynak": "val ızgarası, en yüksek F1",
                                     "val_sonucu": {k: best[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")}}
            card.write_text(json.dumps(cd, indent=1, ensure_ascii=False))
        for tn, items in tests.items():
            raw = [run.raw(it["path"]) for it in items]
            raws_all[(name, tn)] = raw
            gts = [it["gt"] for it in items]
            for c, u, pn in PAIRS:
                dets = [boxes(r, mt, c, u) for r, mt, _ in raw]
                out["ayni_esik"].setdefault(tn, {}).setdefault(f"{c:.2f}/{u:.2f}", {})[name] = {
                    **counts(dets, gts), **focus(dets, items)}
            c, u, src = valopt[name]
            dets = [boxes(r, mt, c, u) for r, mt, _ in raw]
            low = [boxes(r, mt, 0.001, u) for r, mt, _ in raw]
            aps = [ap_at(low, gts, t) for t in np.arange(0.5, 0.951, 0.05)]
            lat = np.array([x[2] for x in raw])
            out["val_optimum"].setdefault(tn, {})[name] = {
                "conf": c, "nms": u, "esik_kaynagi": src, **counts(dets, gts), **focus(dets, items),
                "mAP50": round(aps[0], 4), "mAP50_95": round(float(np.mean(aps)), 4),
                "cpu_2thread_ms_medyan": round(float(np.median(lat)), 2),
                "cpu_2thread_ms_p95": round(float(np.percentile(lat, 95)), 2)}
            print("kara", name, tn, out["val_optimum"][tn][name]["f1"], flush=True)
    res["kara_karsilastirma"] = out
    return valopt, raws_all, tests


# ================================================================ 2) kara füzyonu
def ground_feats(d, T, D):
    x1, y1 = max(0, int(d["xyxy"][0])), max(0, int(d["xyxy"][1]))
    x2, y2 = min(T.shape[1], int(math.ceil(d["xyxy"][2]))), min(T.shape[0], int(math.ceil(d["xyxy"][3])))
    t = T[y1:y2, x1:x2]
    if t.size == 0:
        return {"band_frac": 0.0, "dh": float("nan"), "df": float("nan"), "w_m": float("nan"), "h_m": float("nan")}
    band = (t >= HUMAN_BAND[0]) & (t <= HUMAN_BAND[1])
    dd = D[y1:y2, x1:x2]
    dh = float(np.nanmedian(dd[band])) if band.sum() >= 3 and np.isfinite(dd[band]).any() else float("nan")
    valid = dd[np.isfinite(dd)]
    df = float(np.percentile(valid, 20)) if valid.size else float("nan")
    return {"band_frac": float(band.mean()), "dh": dh, "df": df,
            "w_m": (x2 - x1) * dh / GFX if np.isfinite(dh) else float("nan"),
            "h_m": (y2 - y1) * dh / GFX if np.isfinite(dh) else float("nan")}


def t_pass(f, tt):
    return f["band_frac"] >= tt


def d_pass(f, tt, td):
    return (t_pass(f, tt) and np.isfinite(f["dh"]) and np.isfinite(f["df"]) and abs(f["dh"] - f["df"]) <= td
            and max(f["w_m"], f["h_m"]) <= 2.2)


def ground_units(raw, items, c, u):
    """Her RGB tespiti bir aday; doğru/yanlış etiketi tam RGB çıktısı üzerinde bir kez belirlenir."""
    units = []
    for (r, mt, _), it in zip(raw, items):
        dets = boxes(r, mt, c, u)
        flags = {}
        used = set()
        for k in sorted(range(len(dets)), key=lambda k: -dets[k]["confidence"]):
            best, bj = 0.0, -1
            for j, g in enumerate(it["gt"]):
                if j in used:
                    continue
                from labels import iou
                v = iou(dets[k]["xyxy"], g)
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                used.add(bj)
                flags[k] = bj
        T = read_thermal_k(it["thermal"])
        D = read_depth_m(it["depth"])
        cat = neg_category(it["meta"].get("negative_type")) if not it["gt"] else "pozitif_goruntu"
        for k, d in enumerate(dets):
            units.append({"true": k in flags, "gt": (str(it["path"]), flags.get(k)), "cat": cat,
                          "f": ground_feats(d, T, D)})
    return units


def fusion_counts(units, keep, n_gt):
    tp = sum(1 for x, k in zip(units, keep) if x["true"] and k)
    fp = sum(1 for x, k in zip(units, keep) if not x["true"] and k)
    tn = sum(1 for x, k in zip(units, keep) if not x["true"] and not k)
    lost = sum(1 for x, k in zip(units, keep) if x["true"] and not k)
    p, r, f1 = pr(tp, fp, n_gt - tp)
    cats = Counter(x["cat"] for x, k in zip(units, keep) if not x["true"] and k)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": n_gt - tp, "precision": p, "recall": r, "f1": f1,
            "fuzyon_nedeniyle_kaybedilen_gercek_kazazede": lost, "fp_kategori": dict(cats)}


def ground_fusion(res, valopt, raws_all, tests):
    c, u, _ = valopt["V4"]
    run = Runner(GROUND_MODELS["V4"], 320)
    val = load_ground(ROOT / "dataset_kara_v4", "val")
    vraw = [run.raw(it["path"]) for it in val]
    vu = ground_units(vraw, val, c, u)
    vgt = sum(len(it["gt"]) for it in val)
    bt = max(T_GRID, key=lambda tt: (fusion_counts(vu, [t_pass(x["f"], tt) for x in vu], vgt)["f1"], -tt))
    bd = max(D_GRID, key=lambda td: (fusion_counts(vu, [d_pass(x["f"], bt, td) for x in vu], vgt)["f1"], td))
    items = tests["yeni_test"]
    tu = ground_units(raws_all[("V4", "yeni_test")], items, c, u)
    ngt = sum(len(it["gt"]) for it in items)
    modes = {"yalniz_RGB": [True] * len(tu), "RGB+Termal": [t_pass(x["f"], bt) for x in tu],
             "RGB+Termal+Derinlik": [d_pass(x["f"], bt, bd) for x in tu]}
    out = {"model": "V4", "conf": c, "nms": u, "test": "yeni_test",
           "parametreler_val_secimi": {"termal_insan_bandi_orani_esigi": bt, "derinlik_tutarlilik_esigi_m": bd,
                                       "azami_fiziksel_boyut_m": 2.2, "val_goruntu": len(val)},
           "tanim": ("Aday = V4'ün her RGB tespiti. RGB+T: kutudaki insan bandı (298.29-312.25 K) piksel oranı >= eşik. "
                     "RGB+T+D: ek olarak insan bandı piksellerinin medyan derinliği kutudaki ön yüzey derinliğiyle "
                     "(20. yüzdelik) tutarlı ve kutunun fiziksel boyutu <= 2.2 m. TN = füzyonun reddettiği yanlış RGB "
                     "tespiti; kaybedilen = RGB'nin doğru bulduğu ama füzyonun reddettiği kazazede."),
           "modlar": {}}
    base = None
    for m, keep in modes.items():
        r_ = fusion_counts(tu, keep, ngt)
        if base is None:
            base = r_
        r_["yanlis_pozitif_azalma_orani"] = round((base["fp"] - r_["fp"]) / base["fp"], 4) if base["fp"] else None
        r_["kategori_fp_azalma_orani"] = {k: round((v - r_["fp_kategori"].get(k, 0)) / v, 4)
                                          for k, v in base["fp_kategori"].items() if v}
        out["modlar"][m] = r_
    res["kara_fuzyon"] = out
    print("kara füzyon", {m: (v["fp"], v["tp"]) for m, v in out["modlar"].items()}, flush=True)


# ================================================================ 3) hava füzyonu
def in_box(pt, b, pad=2):
    return b[0] - pad <= pt[0] <= b[2] + pad and b[1] - pad <= pt[1] <= b[3] + pad


def aerial_depth_ok(c, D):
    """Adayın derinlikten fiziksel alanı ve çevresine göre yüksekliği insan sınırlarında mı."""
    if D is None:
        return None
    import cv2
    ys, xs = c["mask_idx"]
    dz = np.nanmedian(D[ys, xs])
    m = np.zeros(D.shape, np.uint8)
    m[ys, xs] = 1
    ring = cv2.dilate(m, np.ones((15, 15), np.uint8)) - cv2.dilate(m, np.ones((7, 7), np.uint8))
    dr = np.nanmedian(D[ring > 0]) if (ring > 0).any() else np.nan
    if not np.isfinite(dz) or not np.isfinite(dr):
        return False
    area = len(xs) * (dz / AFX) ** 2
    height = dr - dz
    return bool(0.03 <= area <= 1.5 and -0.2 <= height <= 1.3)


def greedy_confirm(cands, dets, radius=RADIUS_PX):
    """V3'teki açgözlü kural: her aday, merkezi < radius olan en güvenli kutuyla doğrulanır (kutu tekrar kullanılabilir)."""
    out = {}
    for i, c in enumerate(cands):
        best, bj = -1.0, -1
        for j, d in enumerate(dets):
            cx, cy = center(d["xyxy"])
            if math.hypot(cx - c["pixel"][0], cy - c["pixel"][1]) < radius and d["confidence"] > best:
                best, bj = d["confidence"], j
        if bj >= 0:
            out[i] = bj
    return out


def aerial_frame_units(it, dets, matcher):
    T = read_thermal_k(it["thermal"])
    D = read_depth_m(it["depth"])
    cands = [c for c in thermal_candidates_from(T) if not any(in_box(c["pixel"], b) for b in it["ignore"])]
    dets = drop_ignored(dets, it)
    pairs = matcher(cands, dets)
    used = set(pairs.values())
    units = []
    for i, c in enumerate(cands):
        d = dets[pairs[i]] if i in pairs else None
        units.append({"pt": c["pixel"], "rgb": d is not None, "conf": d["confidence"] if d else 0.0,
                      "thermal": c["human_band_frac"] >= 0.5, "has_c": True, "depth": aerial_depth_ok(c, D),
                      "band": c["human_band_frac"]})
    for j, d in enumerate(dets):
        if j not in used:
            units.append({"pt": center(d["xyxy"]), "rgb": True, "conf": d["confidence"], "thermal": False,
                          "has_c": False, "depth": None, "band": 0.0})
    # doğruluk: birim merkezi bir GT kutusunda; GT başına tek birim (öncelik/güven sırasıyla)
    order = sorted(range(len(units)), key=lambda k: (-units[k]["rgb"] * units[k]["thermal"], -units[k]["conf"],
                                                     -units[k]["band"]))
    used_gt = set()
    for k in order:
        units[k]["gt"] = None
        for g, b in enumerate(it["gt"]):
            if g not in used_gt and in_box(units[k]["pt"], b):
                used_gt.add(g)
                units[k]["gt"] = g
                break
    return units, pairs, dets, cands


def aerial_fusion_eval(items, raw, with_depth, matcher):
    modes = ["yalniz_RGB", "RGB+Termal_kati"] + (["RGB+Termal+Derinlik_kati"] if with_depth else []) + [
        "yumusak_onceliklendirme"]
    agg = {m: Counter() for m in modes}
    lost_vs_rgb = Counter()
    ranks, prio = [], Counter()
    false_ahead = []
    n_gt = 0
    for it, (r, mt, _) in zip(items, raw):
        dets = boxes(r, mt, *A_TH)
        units, _, _, _ = aerial_frame_units(it, dets, matcher)
        n_gt += len(it["gt"])
        detectable = {u["gt"] for u in units if u["gt"] is not None}
        rgb_found = {u["gt"] for u in units if u["gt"] is not None and u["rgb"]}

        def p1(u):
            return u["rgb"] and u["thermal"] and (u["depth"] is not False if with_depth else True)
        keep = {"yalniz_RGB": [u["rgb"] for u in units],
                "RGB+Termal_kati": [u["rgb"] and u["thermal"] for u in units],
                "yumusak_onceliklendirme": [True for _ in units]}
        if with_depth:
            keep["RGB+Termal+Derinlik_kati"] = [u["rgb"] and u["thermal"] and bool(u["depth"]) for u in units]
        for m in modes:
            kept_gt = {u["gt"] for u, k in zip(units, keep[m]) if k and u["gt"] is not None}
            a = agg[m]
            a["tp"] += len(kept_gt)
            a["fp"] += sum(1 for u, k in zip(units, keep[m]) if k and u["gt"] is None)
            a["tn"] += sum(1 for u, k in zip(units, keep[m]) if not k and u["gt"] is None)
            a["lost_any"] += len(detectable - kept_gt)
            a["lost_vs_rgb"] += len(rgb_found - kept_gt)
        # yumuşak: öncelik 1 = RGB+T(+D) destekli aday, 2 = RGB desteksiz termal aday (silinmez), 3 = yalnız RGB
        for u in units:
            u["prio"] = 1 if p1(u) else (2 if u["has_c"] else 3)
        ordered = sorted(units, key=lambda u: (u["prio"], -u["conf"], -u["band"]))
        nf = 0
        for pos, u in enumerate(ordered, 1):
            if u["gt"] is None:
                nf += 1
            else:
                ranks.append(pos)
                prio[u["prio"]] += 1
                false_ahead.append(nf)
    out = {}
    for m in modes:
        a = agg[m]
        p, r_, f1 = pr(a["tp"], a["fp"], n_gt - a["tp"])
        out[m] = {"tp": a["tp"], "fp": a["fp"], "tn": a["tn"], "fn": n_gt - a["tp"], "precision": p, "recall": r_,
                  "f1": f1, "fuzyon_nedeniyle_kaybedilen_gercek_kazazede": a["lost_any"],
                  "rgb_bulmustu_fuzyon_kaybetti": a["lost_vs_rgb"]}
    base_fp = out["yalniz_RGB"]["fp"]
    for m in modes:
        out[m]["yanlis_pozitif_azalma_orani_rgbye_gore"] = round((base_fp - out[m]["fp"]) / base_fp, 4) if base_fp else None
    rk = np.array(ranks) if ranks else np.zeros(1)
    out["yumusak_onceliklendirme"]["gercek_kazazede_sira_konumu"] = {
        "n": len(ranks), "medyan": float(np.median(rk)), "ortalama": round(float(rk.mean()), 2),
        "p90": float(np.percentile(rk, 90)), "oncelik_dagilimi": {f"oncelik_{k}": v for k, v in sorted(prio.items())},
        "onunde_kalan_yanlis_aday_ortalama": round(float(np.mean(false_ahead)), 3) if false_ahead else None,
        "onunde_hic_yanlis_aday_olmayan_orani": round(float(np.mean(np.array(false_ahead) == 0)), 4) if false_ahead else None}
    return out


def matching_audit(items, raw):
    """Eski açgözlü kuralda tek RGB kutusunun birden fazla adayı doğruladığı durumlar; birebir eşleştirmede 0."""
    multi_boxes = multi_false = 0
    p1 = {"acgozlu": Counter(), "birebir": Counter()}
    for it, (r, mt, _) in zip(items, raw):
        dets = boxes(r, mt, *A_TH)
        T = read_thermal_k(it["thermal"])
        cands = [c for c in thermal_candidates_from(T) if not any(in_box(c["pixel"], b) for b in it["ignore"])]
        dd = drop_ignored(dets, it)
        g = greedy_confirm(cands, dd)
        h = pair_one_to_one(cands, dd)
        per = Counter(g.values())
        multi_boxes += sum(1 for v in per.values() if v > 1)
        for i, j in g.items():
            human = any(in_box(cands[i]["pixel"], b) for b in it["gt"]) and cands[i]["human_band_frac"] >= 0.5
            if per[j] > 1 and not human:
                multi_false += 1
        for name, mp in (("acgozlu", g), ("birebir", h)):
            for i in mp:
                human = any(in_box(cands[i]["pixel"], b) for b in it["gt"]) and cands[i]["human_band_frac"] >= 0.5
                p1[name]["dogru" if human else "yanlis"] += 1
    return {"acgozlu_birden_fazla_aday_dogrulayan_rgb_kutusu": multi_boxes,
            "acgozlu_paylasilan_kutuyla_dogrulanan_insan_olmayan_aday": multi_false,
            "birebir_birden_fazla_aday_dogrulayan_rgb_kutusu": 0,
            "rgb_dogrulamali_aday": {k: {"dogru": v["dogru"], "yanlis": v["yanlis"],
                                         "kesinlik": round(v["dogru"] / max(1, v["dogru"] + v["yanlis"]), 4)}
                                     for k, v in p1.items()}}


def aerial_fusion(res):
    run = Runner(V3_PROJECT / "models/hava_yolo11n_640.onnx", 640)
    out = {"model": "mevcut hava_yolo11n_640 FP32 (V3, değiştirilmedi)", "conf": A_TH[0], "nms": A_TH[1],
           "tanim": ("Birim = termal aday (>300 K, 9 px gruplama, >= 6 px) ile birebir eşleşen RGB tespiti çifti, "
                     "eşleşmeyen termal aday veya eşleşmeyen RGB tespiti. Doğru = birim merkezi bir kazazede kutusunda "
                     "(kazazede başına tek birim). T desteği: adayın insan bandı oranı >= 0.5. D desteği: derinlikten "
                     "fiziksel alan 0.03-1.5 m² ve çevreye göre yükseklik -0.2..1.3 m. Katı: yalnız destekli birimler "
                     "çıktı. Yumuşak: tüm birimler çıktı, öncelik 1 = RGB+T(+D) destekli, 2 = RGB desteksiz termal "
                     "aday (SİLİNMEZ), 3 = yalnız RGB. Belirsiz (<12 px) ve sabit dünya kazazedeleri yok sayılır."),
           "testler": {}}
    for tn, spec in AERIAL_TESTS.items():
        items = load_aerial(*spec)
        raw = [run.raw(it["path"]) for it in items]
        wd = all(it["depth"] is not None for it in items)
        out["testler"][tn] = {"goruntu": len(items), "derinlik_var": wd,
                              "birebir": aerial_fusion_eval(items, raw, wd, pair_one_to_one),
                              "acgozlu_eski": aerial_fusion_eval(items, raw, wd, greedy_confirm),
                              "eslestirme_denetimi": matching_audit(items, raw)}
        print("hava füzyon", tn, flush=True)
    res["hava_fuzyon"] = out


# ================================================================ 4) hava alternatifleri
def alt_metrics(r, items):
    by = {f["image"]: f for f in r["frames"]}
    fr = [by[it["path"].name] for it in items]
    dets = [drop_ignored(f["dets"], it) for f, it in zip(fr, items)]
    low = [drop_ignored(f["low"], it) for f, it in zip(fr, items)]
    gts = [it["gt"] for it in items]
    c = counts(dets, gts)
    tot = np.array([f["total_ms"] for f in fr])
    inf = np.array([f["inference_ms"] for f in fr])
    return {"precision": c["precision"], "recall": c["recall"], "f1": c["f1"], "tp": c["tp"], "fp": c["fp"],
            "fn": c["fn"], "mAP50": round(ap_at(low, gts, 0.5), 4), "model_mb": r["model_mb"],
            "ram_mb_tepe_artis": r["ram_mb_tepe_artis"],
            "cikarim_ms_medyan": round(float(np.median(inf)), 2), "cikarim_ms_p95": round(float(np.percentile(inf, 95)), 2),
            "toplam_kare_ms_medyan": round(float(np.median(tot)), 2),
            "toplam_kare_ms_p95": round(float(np.percentile(tot, 95)), 2),
            "toplam_kare_ms_ortalama": round(float(tot.mean()), 2),
            "kare_basina_cikarim_sayisi_ort": round(float(np.mean([f["n_inference"] for f in fr])), 2)}


def aerial_alternatives(res):
    d = ROOT / "logs/hava_alternatif"
    d.mkdir(parents=True, exist_ok=True)
    out = {"esikler": {"conf": A_TH[0], "nms": A_TH[1]}, "olcum": "PC CPU, ONNX Runtime 2 thread; Gemstone ölçümü değil",
           "hedefler": {"recall_kaybi_puan_en_fazla": 2, "mAP50_kaybi_puan_en_fazla": 3, "toplam_sure_azalma_en_az_yuzde": 30},
           "testler": {}}
    for tn, spec in AERIAL_TESTS.items():
        items = load_aerial(*spec)
        rows = {}
        for alt in ALTS:
            f = d / f"{alt}__{tn}.json"
            subprocess.run([PY, str(Path(__file__).parent / "aerial_alt.py"), "--alt", alt, "--test", tn, "--out", str(f)],
                           check=True)
            rows[alt] = alt_metrics(json.loads(f.read_text()), items)
        ref = rows["640_fp32"]
        for alt, m in rows.items():
            rl = round((ref["recall"] - m["recall"]) * 100, 2)
            ml = round((ref["mAP50"] - m["mAP50"]) * 100, 2)
            tr = round((ref["toplam_kare_ms_ortalama"] - m["toplam_kare_ms_ortalama"]) / ref["toplam_kare_ms_ortalama"] * 100, 1)
            m.update({"recall_kaybi_puan": rl, "mAP50_kaybi_puan": ml, "toplam_sure_azalma_yuzde": tr,
                      "kriter_recall": rl <= 2, "kriter_mAP50": ml <= 3, "kriter_sure": tr >= 30})
            m["tum_kriterler"] = m["kriter_recall"] and m["kriter_mAP50"] and m["kriter_sure"]
        out["testler"][tn] = {"goruntu": len(items), "alternatifler": rows}
        print("hava alternatifleri", tn, flush=True)
    res["hava_alternatifler"] = out


def main():
    res = {"not": "Süreler PC CPU (ONNX Runtime, 2 thread) ölçümüdür; Gemstone kartında ölçülmemiştir."}
    valopt, raws_all, tests = ground_compare(res)
    ground_fusion(res, valopt, raws_all, tests)
    aerial_fusion(res)
    aerial_alternatives(res)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/sonuclar_v4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print("DEGERLENDIRME_BITTI")


if __name__ == "__main__":
    main()
