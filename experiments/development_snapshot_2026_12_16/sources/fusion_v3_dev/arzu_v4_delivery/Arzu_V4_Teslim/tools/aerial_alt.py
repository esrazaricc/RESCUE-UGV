#!/usr/bin/env python3
"""Hava modeli düşük maliyetli alternatifleri: tek alternatif, tek test seti, AYRI süreçte (RAM ölçümü temiz olsun).

ONNX Runtime CPU, 2 intra-op thread (kart vekili). Bu bir PC CPU ölçümüdür, Gemstone ölçümü DEĞİLDİR.

Alternatifler (mevcut 640 FP32 modeli = referans; hiçbiri yeniden eğitilmedi, aynı ağırlıklar):
  640_fp32                     mevcut model (V3 projesinden, dokunulmadan)
  kirpma_160                   termal aday çevresinde 160x160 RGB kırpma (ölçek korunur), her aday için çıkarım
  kirpma_160+tam_kare_her_N    kırpmaya ek olarak her N karede bir tam kare 640 RGB taraması (N = 5, 10)
  480_fp32 / 416_fp32 / 320_fp32   aynı ağırlıklar daha küçük girişle
  640_int8                     ONNX statik INT8 (QDQ) nicemleme; kalibrasyon YALNIZ V3 hava EĞİTİM görüntüleri

Kare başına toplam maliyet = ön işleme + (kırpmada: termal aday çıkarımı + kırpma) + tüm çıkarımlar + son işlem
(eşik + NMS + kırpma birleştirme). Diskten görüntü/termal okuma (dosya çözme) hariçtir.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from edge_pipeline import boxes, pre
from paths import ROOT, V3_PROJECT
from v4_data import AERIAL_TESTS, load_aerial, read_thermal_k, thermal_candidates_from

ALT_DIR = ROOT / "models/hava_alternatifler"
REF_ONNX = V3_PROJECT / "models/hava_yolo11n_640.onnx"
CONF, NMS = 0.10, 0.30          # mevcut hava modelinin val'de seçilmiş eşikleri; tüm alternatiflerde aynı
LOW = 0.001
CROP = 160
ALTS = {
    "640_fp32": ("full", REF_ONNX, 640),
    "480_fp32": ("full", ALT_DIR / "hava_480.onnx", 480),
    "416_fp32": ("full", ALT_DIR / "hava_416.onnx", 416),
    "320_fp32": ("full", ALT_DIR / "hava_320.onnx", 320),
    "640_int8": ("full", ALT_DIR / "hava_640_int8.onnx", 640),
    "kirpma_160": ("crop", ALT_DIR / "hava_160.onnx", CROP),
    "kirpma_160+tam_kare_her_5": ("crop_periodic", ALT_DIR / "hava_160.onnx", CROP, 5),
    "kirpma_160+tam_kare_her_10": ("crop_periodic", ALT_DIR / "hava_160.onnx", CROP, 10),
}


def rss_kb(field):
    for l in open("/proc/self/status"):
        if l.startswith(field):
            return int(l.split()[1])
    return 0


def session(p):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = 2, 1
    s = ort.InferenceSession(str(p), sess_options=o, providers=["CPUExecutionProvider"])
    return s, s.get_inputs()[0].name


def nms(dets, thr, k=20):
    dets = sorted(dets, key=lambda d: -d["confidence"])
    out = []
    for d in dets:
        a = d["xyxy"]
        ok = True
        for o in out:
            b = o["xyxy"]
            iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = iw * ih
            u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if u > 0 and inter / u > thr:
                ok = False
                break
        if ok:
            out.append(d)
            if len(out) >= k:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", required=True, choices=list(ALTS))
    ap.add_argument("--test", required=True, choices=list(AERIAL_TESTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = ALTS[a.alt]
    items = load_aerial(*AERIAL_TESTS[a.test])
    base_rss = rss_kb("VmRSS:")
    mode, onnx, sz = spec[0], spec[1], spec[2]
    s, name = session(onnx)
    full = session(REF_ONNX) if mode == "crop_periodic" else None
    period = spec[3] if mode == "crop_periodic" else None
    files = [onnx] + ([REF_ONNX] if full else [])
    for _ in range(3):
        s.run(None, {name: np.zeros((1, 3, sz, sz), np.float32)})
        if full:
            full[0].run(None, {full[1]: np.zeros((1, 3, 640, 640), np.float32)})
    frames = []
    for i, it in enumerate(items):
        img = Image.open(it["path"]).convert("RGB")
        arr = np.asarray(img)
        therm = read_thermal_k(it["thermal"]) if mode != "full" else None      # dosya okuma süreye dahil değil
        inf_ms, n_inf = 0.0, 0
        t0 = time.perf_counter()
        raws = []
        if mode == "full":
            x, meta = pre(img, sz)
            t = time.perf_counter()
            r = s.run(None, {name: x})[0]
            inf_ms += (time.perf_counter() - t) * 1000
            n_inf += 1
            dets = boxes(r, meta, CONF, NMS)
            raws.append((r, meta, (0, 0)))
        else:
            cands = thermal_candidates_from(therm)
            dets = []
            for c in cands:
                cx, cy = c["pixel"]
                x0 = int(min(max(round(cx - CROP / 2), 0), arr.shape[1] - CROP))
                y0 = int(min(max(round(cy - CROP / 2), 0), arr.shape[0] - CROP))
                x = np.ascontiguousarray(arr[y0:y0 + CROP, x0:x0 + CROP].astype(np.float32).transpose(2, 0, 1)[None]
                                         / 255)
                meta = (1.0, 0, 0, CROP, CROP)
                t = time.perf_counter()
                r = s.run(None, {name: x})[0]
                inf_ms += (time.perf_counter() - t) * 1000
                n_inf += 1
                for d in boxes(r, meta, CONF, NMS):
                    q = d["xyxy"]
                    dets.append({"xyxy": [q[0] + x0, q[1] + y0, q[2] + x0, q[3] + y0], "confidence": d["confidence"]})
                raws.append((r, meta, (x0, y0)))
            if full and i % period == 0:
                x, meta = pre(img, 640)
                t = time.perf_counter()
                r = full[0].run(None, {full[1]: x})[0]
                inf_ms += (time.perf_counter() - t) * 1000
                n_inf += 1
                dets += boxes(r, meta, CONF, NMS)
                raws.append((r, meta, (0, 0)))
            dets = nms(dets, NMS)
        total_ms = (time.perf_counter() - t0) * 1000
        low = []                                         # mAP için düşük eşik (süre dışı)
        for r, meta, (ox, oy) in raws:
            for d in boxes(r, meta, LOW, NMS):
                q = d["xyxy"]
                low.append({"xyxy": [q[0] + ox, q[1] + oy, q[2] + ox, q[3] + oy], "confidence": d["confidence"]})
        low = nms(low, NMS) if len(raws) > 1 else low
        frames.append({"image": it["path"].name, "dets": dets, "low": low, "inference_ms": inf_ms,
                       "n_inference": n_inf, "total_ms": total_ms})
    peak = rss_kb("VmHWM:")
    res = {"alt": a.alt, "test": a.test, "files": [str(f) for f in files],
           "model_mb": round(sum(Path(f).stat().st_size for f in files) / 2 ** 20, 2),
           "ram_mb_tepe_artis": round((peak - base_rss) / 1024, 1), "ram_mb_tepe_toplam": round(peak / 1024, 1),
           "frames": frames}
    Path(a.out).write_text(json.dumps(res))
    print("OK", a.alt, a.test, len(frames), res["model_mb"], res["ram_mb_tepe_artis"])


if __name__ == "__main__":
    main()
