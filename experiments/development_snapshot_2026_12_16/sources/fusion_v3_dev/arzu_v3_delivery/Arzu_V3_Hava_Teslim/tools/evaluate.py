#!/usr/bin/env python3
"""Değerlendirme (kart hattı: ONNX Runtime CPU 2 thread, letterbox 114, ham [1,5,N], açgözlü NMS; eşleşme IoU >= 0.5).

KARA: V2 (teslim edilen eşikler 0.55/0.30, değiştirilmeden) ve V3 (eşikler V3 val'inde seçilir) AYNI bağımsız test
      setinde (dataset_kara/test). Genel P/R/F1/mAP50/mAP50-95 + çıkarım süresi + istenen senaryolar:
        1 kısmi görünürlük (yalnız baş / bacak / kol-yan / üst gövde)   2 insan modeli, kıyafet, yatış pozisyonu
        3 kamera açısı ve mesafe   4 karanlık, gölge, düşük kontrast   5 insana benzeyen nesneler (negatif)
        6 eğitimde kullanılmamış dünyalar
      Senaryo alt kümeleri GÖRÜNTÜ düzeyindedir: hedef insanı o özelliği taşıyan görüntüler (o görüntülerdeki tüm
      kutularla) için tam metrikler; ayrıca kutu düzeyinde recall kırılımı.
HAVA: hava modeli (eşikler hava val'inde) dataset_hava/test'te; belirsiz (<12 px) kutulara düşen tespit sayılmaz.
      Dünyanın 3 sabit kazazedesi her Sevde karesinde aynı yerde: sonuçlar onlar DAHİL ve HARİÇ.
      Termal aday + RGB birleştirme: adaylar hava termal görüntüsünden (>300 K, >=6 px bileşen); "RGB'siz adayı ele"
      ile "eleme, önceliklendir" politikaları karşılaştırılır.
Çıktı: reports/sonuclar.json ; eşikler model kartına (models/<ad>.json -> secilen_esikler) yazılır.
"""
import json
import math
import time
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from aerial import world_to_pixel
from aerial_verify import fuse
from edge_pipeline import boxes, pre
from labels import iou
from paths import ROOT, V2_PROJECT, rel
from scene import body_frame

CONF_GRID = [round(c, 2) for c in np.arange(0.10, 0.951, 0.05)]
IOU_GRID = [0.3, 0.45, 0.6, 0.7]
BOARD_MS_OLD_320 = 364.4      # önceki teslim: 320 girişli YOLO11n'in Gemstone'da ölçülen süresi
PC_MS_OLD_320 = 16.7          # aynı modelin bu PC'de CPU 2 thread süresi -> oranla Gemstone tahmini
V2_ONNX = V2_PROJECT / "models/new_v2/victim_yolo11n_320.onnx"
V2_THR = (0.55, 0.30)
RUNS = ("normal", "los", "karanlik", "dunyaB_esra_v6", "dunyaC_senaryoA")
HUMAN_BAND = (298.29, 312.25)


class Runner:
    def __init__(self, onnx, sz):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = 2, 1
        self.s = ort.InferenceSession(str(onnx), sess_options=o, providers=["CPUExecutionProvider"])
        self.name, self.sz = self.s.get_inputs()[0].name, sz
        for _ in range(3):
            self.s.run(None, {self.name: np.zeros((1, 3, sz, sz), np.float32)})

    def raw(self, path):
        img = Image.open(path).convert("RGB")
        t = time.perf_counter()
        x, meta = pre(img, self.sz)
        r = self.s.run(None, {self.name: x})[0]
        boxes(r, meta, 0.5, 0.45)                     # son işleme süresi dahil
        return r, meta, (time.perf_counter() - t) * 1000


# ---------------------------------------------------------------- metrikler
def match(preds, gt, thr=0.5):
    used, flags, gt_hit = set(), [], [False] * len(gt)
    for p in sorted(preds, key=lambda b: -b["confidence"]):
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j not in used:
                v = iou(p["xyxy"], g)
                if v > best:
                    best, bj = v, j
        if best >= thr:
            used.add(bj)
            gt_hit[bj] = True
            flags.append((p["confidence"], 1))
        else:
            flags.append((p["confidence"], 0))
    return flags, len(gt) - len(used), gt_hit


def counts(dets, gts):
    tp = fp = fn = img_fp = n_neg = 0
    for preds, gt in zip(dets, gts):
        flags, f, _ = match(preds, gt)
        t = sum(x[1] for x in flags)
        tp, fp, fn = tp + t, fp + len(flags) - t, fn + f
        n_neg += not gt
        img_fp += (not gt) and bool(preds)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "negatif_goruntu": n_neg, "negatif_goruntude_fp_olan": img_fp}


def ap_at(dets, gts, thr):
    allf, npos = [], 0
    for preds, gt in zip(dets, gts):
        flags, _, _ = match(preds, gt, thr)
        allf += flags
        npos += len(gt)
    if not npos:
        return None
    allf.sort(key=lambda x: -x[0])
    tps = np.cumsum([f[1] for f in allf]) if allf else np.zeros(0)
    fps = np.cumsum([1 - f[1] for f in allf]) if allf else np.zeros(0)
    rec = tps / npos
    prec = tps / np.maximum(tps + fps, 1e-9)
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float((getattr(np, "trapezoid", None) or np.trapz)(np.interp(x, mrec, mpre), x))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def full_metrics(dets, low, gts):
    c = counts(dets, gts)
    aps = [ap_at(low, gts, t) for t in np.arange(0.5, 0.951, 0.05)]
    c["goruntu"] = len(gts)
    c["precision_ci95"] = wilson(c["tp"], c["tp"] + c["fp"])
    c["recall_ci95"] = wilson(c["tp"], c["tp"] + c["fn"])
    c["mAP50"] = None if aps[0] is None else round(aps[0], 4)
    c["mAP50_95"] = None if aps[0] is None else round(float(np.mean(aps)), 4)
    return c


def select_thresholds(run, val):
    raws = [run.raw(it["path"])[:2] for it in val]
    gts = [it["gt"] for it in val]
    grid = []
    for c in CONF_GRID:
        for u in IOU_GRID:
            m = counts([drop_ignored(boxes(r, mt, c, u), it) for (r, mt), it in zip(raws, val)], gts)
            grid.append({"conf": c, "nms_iou": u, **m})
    best = max(grid, key=lambda g: (g["f1"], g["precision"], g["conf"]))
    return best["conf"], best["nms_iou"], best


def timing(lat):
    a = np.array(lat)
    med = float(np.median(a))
    return {"cpu2thread_ms_medyan": round(med, 2), "cpu2thread_ms_p95": round(float(np.percentile(a, 95)), 2),
            "gemstone_tahmini_ms": round(med * BOARD_MS_OLD_320 / PC_MS_OLD_320, 0),
            "not": f"Gemstone tahmini = bu PC süresi x ({BOARD_MS_OLD_320}/{PC_MS_OLD_320}); kartta ölçülmedi"}


# ---------------------------------------------------------------- veri
def scenes():
    out = {}
    for L in RUNS:
        f = ROOT / "data/raw" / L / "scenes.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                p = json.loads(line)
                out[p["scene"]] = p
    return out


def load_split(ds, sp, w, h):
    mf = ROOT / ds / "manifest.json"
    man = {m["image"]: m for m in json.loads(mf.read_text())} if mf.exists() else {}
    items = []
    for p in sorted((ROOT / ds / sp / "images").glob("*.png")):
        gt = []
        for l in (ROOT / ds / sp / "labels" / f"{p.stem}.txt").read_text().split("\n"):
            if l.strip():
                _, cx, cy, bw, bh = map(float, l.split())
                gt.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        m = man.get(f"{sp}/images/{p.name}")
        items.append({"path": p, "gt": gt, "meta": m,
                      "gt_meta": [b for b in m["boxes"] if not b["uncertain"]] if m else [{}] * len(gt),
                      "ignore": [b["bbox"] for b in m["boxes"] if b["uncertain"]] if m else []})
        assert len(items[-1]["gt"]) == len(items[-1]["gt_meta"]), p
    return items


def drop_ignored(dets, it):
    """Belirsiz (çok küçük görünür) insan bölgesine düşen tespitler ne doğru ne yanlış sayılır."""
    if not it["ignore"]:
        return dets
    out = []
    for d in dets:
        cx, cy = (d["xyxy"][0] + d["xyxy"][2]) / 2, (d["xyxy"][1] + d["xyxy"][3]) / 2
        if any(iou(d["xyxy"], g) >= 0.5 for g in it["gt"]):
            out.append(d)
        elif any((b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2) or iou(d["xyxy"], b) > 0.1
                 for b in it["ignore"]):
            continue
        else:
            out.append(d)
    return out


def contrast_bin(c):
    if c is None:
        return "olculemedi"
    return "dusuk_<0.10" if c < 0.10 else ("orta_0.10-0.25" if c < 0.25 else "yuksek_>=0.25")


def angle_bin(a):
    return "0-30 (bas/ayak yonu)" if a < 30 else ("30-60" if a < 60 else "60-90 (yandan)")


def dist_bin(d):
    return "yakin_1.5-3m" if d < 3 else ("orta_3-5m" if d < 5 else ("uzak_5-8m" if d < 8 else "8m+"))


def base_model(kind):
    return kind.split("_")[0]


def ground_box_attrs(it, sc):
    """Her GT kutusu için kırılım özellikleri."""
    m = it["meta"]
    p = sc[m["scene"]]
    hum = {f'{h["kind"]}#{h["idx"]}': h for h in p["humans"]}
    cam = m["cam"]
    out = []
    for b in it["gt_meta"]:
        h = hum.get(b.get("who"))
        a = {"isik": m["light"], "dunya": m["world"], "kontrast": contrast_bin(b.get("contrast"))}
        if h:
            f = body_frame(h["kind"], h["x"], h["y"], h["yaw"], h["pose"])
            d = math.hypot(h["center"][0] - cam[0], h["center"][1] - cam[1])
            bear = math.atan2(cam[1] - h["center"][1], cam[0] - h["center"][0])
            r = (bear - math.atan2(f["axis"][1], f["axis"][0])) % math.pi
            a.update({"insan_modeli": base_model(h["kind"]), "kiyafet": h["clothing"], "poz": h["pose"],
                      "ortulme": h["occlusion"], "gorunur_bolge": h.get("visible_region") or "kismi_degil",
                      "mesafe": dist_bin(d), "bakis_acisi": angle_bin(math.degrees(min(r, math.pi - r)))})
        else:
            a["insan_modeli"] = "dunya_kazazedesi_marcus" if "dunya" in b.get("kind", "") else "bilinmiyor"
        out.append(a)
    return out


def target_attrs(it, sc):
    """Görüntünün hedef insanının özellikleri (görüntü düzeyi senaryo alt kümeleri için)."""
    m = it["meta"]
    a = {"isik": m["light"], "dunya": m["world"]}
    if m.get("negative"):
        a["negatif_turu"] = m.get("negative_type", "genel")
        return a
    h = sc[m["scene"]]["humans"][m["target"]]
    tag = f'{h["kind"]}#{h["idx"]}'
    tb = next((b for b in it["gt_meta"] if b.get("who") == tag), None)
    a.update({"insan_modeli": base_model(h["kind"]), "kiyafet": h["clothing"], "poz": h["pose"],
              "ortulme": h["occlusion"], "gorunur_bolge": h.get("visible_region") or "kismi_degil",
              "mesafe": m["distance_band"], "bakis_acisi": angle_bin(m["body_view_angle_deg"]),
              "kontrast": contrast_bin(tb.get("contrast")) if tb else "hedef_etiketsiz"})
    return a


def box_breakdown(dets, items, attrs_fn):
    agg = defaultdict(lambda: [0, 0])
    for preds, it in zip(dets, items):
        _, _, hit = match(preds, it["gt"])
        for h, a in zip(hit, attrs_fn(it)):
            for k, v in a.items():
                agg[(k, v)][0] += int(h)
                agg[(k, v)][1] += 1
    out = defaultdict(dict)
    for (k, v), (t, n) in sorted(agg.items()):
        out[k][v] = {"yakalanan": t, "toplam": n, "recall": round(t / n, 4), "recall_ci95": wilson(t, n)}
    return dict(out)


def image_subsets(dets, low, items, attrs, keys):
    out = {}
    for k in keys:
        groups = defaultdict(list)
        for i, a in enumerate(attrs):
            if k in a:
                groups[a[k]].append(i)
        out[k] = {g: full_metrics([dets[i] for i in ix], [low[i] for i in ix], [items[i]["gt"] for i in ix])
                  for g, ix in sorted(groups.items())}
    return out


def negatives(dets, items, attrs):
    agg = defaultdict(lambda: [0, 0, 0])
    for preds, it, a in zip(dets, items, attrs):
        if it["gt"]:
            continue
        for k in ["tum_negatifler", f"turu_{a.get('negatif_turu', 'genel')}", f"isik_{a['isik']}",
                  f"dunya_{a['dunya']}"]:
            agg[k][0] += int(bool(preds))
            agg[k][1] += len(preds)
            agg[k][2] += 1
    return {k: {"fp_olan_goruntu": f, "fp_kutu": nb, "toplam_goruntu": n, "fp_goruntu_orani": round(f / n, 4),
                "fp_goruntu_orani_ci95": wilson(f, n)} for k, (f, nb, n) in sorted(agg.items())}


def set_card(name, c, u, sel):
    p = ROOT / "models" / f"{name}.json"
    card = json.loads(p.read_text())
    card["secilen_esikler"] = {"conf": c, "nms_iou": u, "kaynak": "val ızgarası, en yüksek F1",
                               "val_sonucu": {k: sel[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")}}
    p.write_text(json.dumps(card, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- kara
def eval_ground(res):
    sc = scenes()
    test = load_split("dataset_kara", "test", 320, 240)
    v3val = load_split("dataset_v3_egitim", "val", 320, 240)
    gts = [it["gt"] for it in test]
    tattrs = [target_attrs(it, sc) for it in test]
    res["kara"] = {"test_goruntu": len(test), "test_pozitif_goruntu": sum(bool(g) for g in gts),
                   "test_negatif_goruntu": sum(not g for g in gts), "test_kutu": sum(len(g) for g in gts),
                   "modeller": {}}
    for name, onnx, thr in (("V2", V2_ONNX, V2_THR), ("V3", ROOT / "models/v3_kara_320.onnx", None)):
        run = Runner(onnx, 320)
        sel = None
        if thr is None:
            c, u, sel = select_thresholds(run, v3val)
            set_card("v3_kara_320", c, u, sel)
        else:
            c, u = thr
        traw = [run.raw(it["path"]) for it in test]
        dets = [boxes(r, mt, c, u) for r, mt, _ in traw]
        low = [boxes(r, mt, 0.001, u) for r, mt, _ in traw]
        res["kara"]["modeller"][name] = {
            "onnx": rel(onnx) if str(onnx).startswith(str(ROOT)) else f"V2 projesi: models/new_v2/{onnx.name}",
            "conf": c, "nms_iou": u, "esik_kaynagi": "V2 teslimindeki eşikler (değiştirilmedi)" if thr else
            "V3 val ızgarası (conf 0.10-0.95, NMS 0.3/0.45/0.6/0.7), en yüksek F1", "val_secim": sel,
            "genel": full_metrics(dets, low, gts),
            "senaryo_goruntu_alt_kumeleri": image_subsets(dets, low, test, tattrs, [
                "gorunur_bolge", "ortulme", "insan_modeli", "kiyafet", "poz", "mesafe", "bakis_acisi", "isik",
                "kontrast", "dunya"]),
            "kutu_recall_kirilimi": box_breakdown(dets, test, lambda it: ground_box_attrs(it, sc)),
            "negatifler": negatives(dets, test, tattrs), "sure": timing([x[2] for x in traw])}
        print(name, json.dumps(res["kara"]["modeller"][name]["genel"]), flush=True)


# ---------------------------------------------------------------- hava
def thermal_candidates(path, raw_dir):
    """Hava termalinden adaylar: >300 K pikseller; ~0.5 m (9 px) içindeki parçalar tek aday (örtücüyle bölünen kişi
    tek aday), toplam >= 6 px. Merkez = sıcak piksellerin ortalaması; insan bandı oranı kaydedilir."""
    t = cv2.imread(str(raw_dir / "aerial/thermal" / path.name), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.01
    warm = (t > 300.0).astype(np.uint8)
    grouped = cv2.dilate(warm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab = cv2.connectedComponents(grouped, connectivity=8)
    out = []
    for i in range(1, n):
        m = (lab == i) & (warm > 0)
        if m.sum() < 6:
            continue
        ys, xs = np.nonzero(m)
        vals = t[m]
        out.append({"pixel": (float(xs.mean()), float(ys.mean())), "area": int(m.sum()),
                    "human_band_frac": float(np.mean((vals >= HUMAN_BAND[0]) & (vals <= HUMAN_BAND[1])))})
    return out


def eval_aerial(res):
    sc = scenes()
    test = load_split("dataset_hava", "test", 640, 640)
    val = load_split("dataset_hava", "val", 640, 640)
    onnx = ROOT / "models/hava_yolo11n_640.onnx"
    run = Runner(onnx, 640)
    c, u, sel = select_thresholds(run, val)
    set_card("hava_yolo11n_640", c, u, sel)
    traw = [run.raw(it["path"]) for it in test]
    dets = [drop_ignored(boxes(r, mt, c, u), it) for (r, mt, _), it in zip(traw, test)]
    low = [drop_ignored(boxes(r, mt, 0.001, u), it) for (r, mt, _), it in zip(traw, test)]
    gts = [it["gt"] for it in test]

    def drop_fixed(d_list, it):
        fixed = [g for g, b in zip(it["gt"], it["gt_meta"]) if b.get("kind") == "dunya_kazazedesi_marcus"]
        keep_gt = [g for g, b in zip(it["gt"], it["gt_meta"]) if b.get("kind") != "dunya_kazazedesi_marcus"]
        return [d for d in d_list if all(iou(d["xyxy"], f) < 0.3 for f in fixed)], keep_gt

    dx, lx, gx = [], [], []
    for d, l, it in zip(dets, low, test):
        a, g = drop_fixed(d, it)
        b, _ = drop_fixed(l, it)
        dx.append(a), lx.append(b), gx.append(g)

    def attrs(it):
        hum = {f'{h["kind"]}#{h["idx"]}': h for h in sc[it["meta"]["scene"]]["humans"]}
        out = []
        for b in it["gt_meta"]:
            h = hum.get(b.get("who"))
            a = {"isik": it["meta"]["light"], "dunya": it["meta"]["world"]}
            if h:
                a.update({"insan_modeli": base_model(h["kind"]), "kiyafet": h["clothing"], "poz": h["pose"],
                          "ortulme": h["occlusion"], "gorunur_bolge": h.get("visible_region") or "kismi_degil",
                          "kontrast": contrast_bin(b.get("contrast"))})
            else:
                a["insan_modeli"] = "dunya_kazazedesi_marcus" if "dunya" in b.get("kind", "") else "bilinmiyor"
            out.append(a)
        return out

    # insana benzeyen nesneler ve sıcak tuzaklar: üzerine düşen tespit = yanlış alarm
    obj_fp = defaultdict(lambda: [0, 0])
    for d, it in zip(dets, test):
        p = sc[it["meta"]["scene"]]
        objs = [(f"benzer_{l['kind']}", l["x"] - 0.9 * math.sin(l["yaw"]), l["y"] + 0.9 * math.cos(l["yaw"]))
                for l in p.get("likes", [])] + [(f"sicak_tuzak_{dc['temperature_k']:.0f}K", dc["x"], dc["y"])
                                                 for dc in p["decoys"] if "temperature_k" in dc]
        for name, x, y in objs:
            uu, vv = world_to_pixel(x, y)
            hit = any(math.hypot((q["xyxy"][0] + q["xyxy"][2]) / 2 - uu, (q["xyxy"][1] + q["xyxy"][3]) / 2 - vv) < 30
                      for q in d)
            for k in (name, "benzer_nesne_toplam" if name.startswith("benzer") else "sicak_tuzak_toplam"):
                obj_fp[k][0] += hit
                obj_fp[k][1] += 1
    obj_fp = {k: {"tespit_edilen_yanlis_alarm": f, "toplam": n, "oran": round(f / n, 4), "oran_ci95": wilson(f, n)}
              for k, (f, n) in sorted(obj_fp.items())}

    # termal adaylar + RGB birleştirme (aerial_verify.fuse ile aynı mantık)
    pol = {"insan_aday": 0, "insan_rgb_dogrulandi": 0, "insan_rgbsiz": 0, "insan_disi_aday": 0,
           "insan_disi_rgb_dogrulandi": 0}
    by_occ = defaultdict(lambda: [0, 0])
    for d, it in zip(dets, test):
        hum = {f'{h["kind"]}#{h["idx"]}': h for h in sc[it["meta"]["scene"]]["humans"]}
        cands = thermal_candidates(it["path"], ROOT / "data/raw" / it["meta"]["scene"].rsplit("_", 1)[0])
        fused = fuse([{"id": i, "pixel": cd["pixel"]} for i, cd in enumerate(cands)], d)
        status = {f["id"]: f["durum"] for f in fused if f["kaynak"] == "termal"}
        for i, cd in enumerate(cands):
            uu, vv = cd["pixel"]
            owner = next((b for b in it["meta"]["boxes"] if b["bbox"][0] - 3 <= uu <= b["bbox"][2] + 3
                          and b["bbox"][1] - 3 <= vv <= b["bbox"][3] + 3), None)
            ok = status[i] == "termal+RGB"
            if owner is not None and cd["human_band_frac"] >= 0.5:
                pol["insan_aday"] += 1
                pol["insan_rgb_dogrulandi"] += ok
                pol["insan_rgbsiz"] += not ok
                h = hum.get(owner.get("who"))
                key = (h.get("visible_region") or h["occlusion"]) if h else (
                    "dunya_kazazedesi" if "dunya" in owner.get("kind", "") else "bilinmiyor")
                if owner["uncertain"]:
                    key += "_(gorunur<12px)"
                by_occ[key][0] += ok
                by_occ[key][1] += 1
            else:
                pol["insan_disi_aday"] += 1
                pol["insan_disi_rgb_dogrulandi"] += ok
    H, N = pol["insan_aday"], pol["insan_disi_aday"]
    fusion = {
        "aday_kaynagi": "hava termal >300 K, >=6 px bağlı bileşen; insan adayı = çoğu insan bandında "
                        "(298.29-312.25 K) ve bir insan kutusunun içinde; diğerleri insan dışı (sıcak tuzak)",
        "sayilar": pol,
        "politika_A_RGBsiz_adayi_ele": {
            "korunan_insan": pol["insan_rgb_dogrulandi"], "kaybedilen_insan": pol["insan_rgbsiz"],
            "insan_koruma_orani": round(pol["insan_rgb_dogrulandi"] / max(H, 1), 4),
            "insan_koruma_ci95": wilson(pol["insan_rgb_dogrulandi"], H),
            "kalan_insan_disi_aday": pol["insan_disi_rgb_dogrulandi"]},
        "politika_B_eleme_onceliklendir": {
            "korunan_insan": H, "kaybedilen_insan": 0,
            "oncelik1_termal+RGB_insan": pol["insan_rgb_dogrulandi"],
            "oncelik2_yalniz_termal_insan": pol["insan_rgbsiz"],
            "oncelik1_insan_disi": pol["insan_disi_rgb_dogrulandi"],
            "oncelik2_insan_disi": N - pol["insan_disi_rgb_dogrulandi"],
            "insan_disi_adaylarin_oncelik2ye_dusme_orani": round(1 - pol["insan_disi_rgb_dogrulandi"] / max(N, 1), 4)},
        "insan_adaylarinin_RGB_dogrulama_orani_ortulmeye_gore": {
            k: {"rgb_dogrulandi": a, "toplam": n, "oran": round(a / n, 4), "ci95": wilson(a, n)}
            for k, (a, n) in sorted(by_occ.items())}}

    res["hava"] = {"test_goruntu": len(test), "test_kutu": sum(len(g) for g in gts),
                   "test_kutu_sabit_kazazedeler_haric": sum(len(g) for g in gx),
                   "yok_sayilan_belirsiz_kutu": sum(len(it["ignore"]) for it in test),
                   "onnx": rel(onnx), "conf": c, "nms_iou": u, "val_secim": sel,
                   "genel_sabit_kazazedeler_dahil": full_metrics(dets, low, gts),
                   "genel_sabit_kazazedeler_haric": full_metrics(dx, lx, gx),
                   "dunyaya_gore": {}, "isiga_gore": {},
                   "kutu_recall_kirilimi": box_breakdown(dets, test, attrs),
                   "benzer_nesne_ve_tuzak_yanlis_alarm": obj_fp,
                   "termal_rgb_birlestirme": fusion, "sure": timing([x[2] for x in traw])}
    for key, field in (("dunyaya_gore", "world"), ("isiga_gore", "light")):
        groups = defaultdict(list)
        for i, it in enumerate(test):
            groups[it["meta"][field]].append(i)
        res["hava"][key] = {g: full_metrics([dx[i] for i in ix], [lx[i] for i in ix], [gx[i] for i in ix])
                            for g, ix in sorted(groups.items())}
    print("hava", json.dumps(res["hava"]["genel_sabit_kazazedeler_haric"]), json.dumps(pol), flush=True)


def main():
    res = {"yontem": "kart hattı (ONNX Runtime CPU 2 thread, letterbox 114, ham [1,5,N], açgözlü NMS), IoU>=0.5; "
                     "mAP 101 noktalı enterpolasyon (conf>=0.001 tespitleri)"}
    eval_ground(res)
    eval_aerial(res)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/sonuclar.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("DEGERLENDIRME_BITTI", flush=True)


if __name__ == "__main__":
    main()
