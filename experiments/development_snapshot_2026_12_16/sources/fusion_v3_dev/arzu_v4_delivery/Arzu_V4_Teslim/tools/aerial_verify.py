#!/usr/bin/env python3
"""Hava kamerası: termal adaylar + RGB görsel doğrulama BİRLEŞTİRME (aday ELENMEZ).

Termal + derinlikten gelen her kazazede adayı korunur; RGB hava modeli (models/hava_yolo11n_640.onnx) tüm 640x640
kareyi bir kez işler ve her adaya bir doğrulama durumu ekler:
  oncelik 1  "termal+RGB"     : adayın ~0.8 m (15 px) yakınında RGB insan tespiti var -> görsel olarak doğrulandı
  oncelik 2  "yalniz_termal"  : RGB tespiti yok. ADAY ELENMEZ: örtülü (enkaz altında, yalnız bir uzvu görünen)
                                kazazede RGB'de görünmeyebilir. Robot/operatör yakından bakmalı.
  oncelik 3  "yalniz_RGB"     : termal adayı olmayan RGB tespiti (ek aday)
Sıralama: önce öncelik, sonra RGB güveni. RGB doğrulaması olmayan termal adayı silmenin kaç kazazedeyi kaçırttığı
değerlendirmede ölçülür (reports/sonuclar.json -> hava.termal_rgb_birlestirme).

  from aerial_verify import AerialVerifier
  v = AerialVerifier()                                  # eşikler models/hava_yolo11n_640.json (val'de seçildi)
  out = v.fuse(rgb_bgr_640x640, [{"id": "c1", "world_xy": [9.5, -10.7]}, {"id": "c2", "pixel": [120, 480]}])

Kamera geometrisi Sevde'nin dünyasındaki aerial_recon (aerial.py: (0,0,30), aşağı bakış, HFOV 60°, 640x640).
Komut satırı: python aerial_verify.py <goruntu.png> <x,y> [<x,y> ...]   (aday dünya koordinatı, metre)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aerial import pixel_to_world, world_to_pixel  # noqa: E402
from edge_pipeline import OnnxVictimModel  # noqa: E402
from paths import V3_PROJECT  # noqa: E402

RADIUS_PX = 15          # ~0.8 m (5.4 cm/piksel)


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def fuse(candidates_px, dets, radius=RADIUS_PX):
    """candidates_px: [{"id", "pixel": (u, v)}], dets: [{"xyxy", "confidence"}] -> birleşik, sıralı aday listesi."""
    used, out = set(), []
    for c in candidates_px:
        u, v = c["pixel"]
        best, bi = None, -1
        for i, d in enumerate(dets):
            du = math.hypot(center(d["xyxy"])[0] - u, center(d["xyxy"])[1] - v)
            if du < radius and (best is None or d["confidence"] > best["confidence"]):
                best, bi = d, i
        if bi >= 0:
            used.add(bi)
        out.append({"id": c.get("id"), "kaynak": "termal", "aday_piksel": [round(u, 1), round(v, 1)],
                    "durum": "termal+RGB" if best else "yalniz_termal", "oncelik": 1 if best else 2,
                    "rgb_guven": round(best["confidence"], 4) if best else 0.0,
                    "rgb_kutu": [round(x, 1) for x in best["xyxy"]] if best else None})
    for i, d in enumerate(dets):
        if i not in used:
            u, v = center(d["xyxy"])
            out.append({"id": f"rgb_{i}", "kaynak": "RGB", "aday_piksel": [round(u, 1), round(v, 1)],
                        "durum": "yalniz_RGB", "oncelik": 3, "rgb_guven": round(d["confidence"], 4),
                        "rgb_kutu": [round(x, 1) for x in d["xyxy"]]})
    out.sort(key=lambda c: (c["oncelik"], -c["rgb_guven"]))
    return out


def pair_one_to_one(candidates_px, dets, radius=RADIUS_PX):
    """V4 BİREBİR eşleştirme (Macar algoritması): bir RGB kutusu en fazla BİR termal adayı, bir aday en fazla BİR RGB
    kutusunu doğrular. Kapı V3 ile aynı (kutu merkezi aday merkezine < radius piksel); kapı içindeki eşleşmelerde
    toplam merkez uzaklığı en aza indirilir. Döner: {aday_indeksi: tespit_indeksi}."""
    from scipy.optimize import linear_sum_assignment
    if not candidates_px or not dets:
        return {}
    big = 1e6
    cost = np.full((len(candidates_px), len(dets)), big)
    for i, c in enumerate(candidates_px):
        u, v = c["pixel"]
        for j, d in enumerate(dets):
            du = math.hypot(center(d["xyxy"])[0] - u, center(d["xyxy"])[1] - v)
            if du < radius:
                cost[i, j] = du
    r, c_ = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(r, c_) if cost[i, j] < big}


def fuse_one_to_one(candidates_px, dets, radius=RADIUS_PX):
    """fuse() ile aynı çıktı ve önceliklendirme (aday SİLİNMEZ), fakat eşleştirme birebir (pair_one_to_one)."""
    pairs = pair_one_to_one(candidates_px, dets, radius)
    out = []
    for i, c in enumerate(candidates_px):
        u, v = c["pixel"]
        best = dets[pairs[i]] if i in pairs else None
        out.append({"id": c.get("id"), "kaynak": "termal", "aday_piksel": [round(u, 1), round(v, 1)],
                    "durum": "termal+RGB" if best else "yalniz_termal", "oncelik": 1 if best else 2,
                    "rgb_guven": round(best["confidence"], 4) if best else 0.0,
                    "rgb_kutu": [round(x, 1) for x in best["xyxy"]] if best else None})
    used = set(pairs.values())
    for i, d in enumerate(dets):
        if i not in used:
            u, v = center(d["xyxy"])
            out.append({"id": f"rgb_{i}", "kaynak": "RGB", "aday_piksel": [round(u, 1), round(v, 1)],
                        "durum": "yalniz_RGB", "oncelik": 3, "rgb_guven": round(d["confidence"], 4),
                        "rgb_kutu": [round(x, 1) for x in d["xyxy"]]})
    out.sort(key=lambda c: (c["oncelik"], -c["rgb_guven"]))
    return out


class AerialVerifier:
    def __init__(self, card=V3_PROJECT / "models/hava_yolo11n_640.json", threads=2):   # mevcut model, değişmedi
        c = json.loads(Path(card).read_text())
        self.conf, self.nms = c["secilen_esikler"]["conf"], c["secilen_esikler"]["nms_iou"]
        self.model = OnnxVictimModel(V3_PROJECT / c["onnx"], c["imgsz"], threads)

    def detect(self, rgb_bgr):
        from PIL import Image
        img = Image.fromarray(np.ascontiguousarray(rgb_bgr[:, :, ::-1]))
        t = time.perf_counter()
        d = self.model(img, self.conf, self.nms)
        return d, (time.perf_counter() - t) * 1000

    def fuse(self, rgb_bgr, candidates):
        dets, ms = self.detect(rgb_bgr)
        cpx = [{"id": c.get("id"), "pixel": c["pixel"] if "pixel" in c else world_to_pixel(*c["world_xy"])}
               for c in candidates]
        out = fuse_one_to_one(cpx, dets)          # V4: birebir eşleştirme
        for o in out:
            o["dunya_xy"] = [round(x, 2) for x in pixel_to_world(*o["aday_piksel"])]
        return {"adaylar": out, "sure_ms": round(ms, 1)}


if __name__ == "__main__":
    import cv2
    img = cv2.imread(sys.argv[1])
    cands = [{"id": f"aday_{i}", "world_xy": [float(v) for v in a.split(",")]} for i, a in enumerate(sys.argv[2:])]
    print(json.dumps(AerialVerifier().fuse(img, cands), indent=1, ensure_ascii=False))
