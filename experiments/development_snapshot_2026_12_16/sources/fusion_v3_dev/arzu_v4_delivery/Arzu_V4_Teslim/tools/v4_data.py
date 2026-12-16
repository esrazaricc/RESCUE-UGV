"""V4 değerlendirme veri yükleyicileri. Eski test setleri V3 projesinden YALNIZ OKUNUR."""
import json
from pathlib import Path

import cv2
import numpy as np

from paths import ROOT, V3_PROJECT

HUMAN_BAND = (298.29, 312.25)
GROUND_W, GROUND_H, AERIAL_S = 320, 240, 640

GROUND_TESTS = {
    "eski_test": (V3_PROJECT / "dataset_kara", "test"),
    "yeni_test": (ROOT / "dataset_kara_v4", "test_yeni"),
}
AERIAL_TESTS = {
    "eski_test": (V3_PROJECT / "dataset_hava", "test"),
    "yeni_test": (ROOT / "dataset_hava_v4", "test_yeni"),
}


def _manifest(ds):
    f = ds / "manifest.json"
    return {m["image"]: m for m in json.loads(f.read_text())} if f.exists() else {}


def _labels(p, w, h):
    gt = []
    if p.exists():
        for l in p.read_text().split("\n"):
            if l.strip():
                _, cx, cy, bw, bh = map(float, l.split())
                gt.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return gt


def load_ground(ds, sp):
    """Kara: gt = etiket dosyası (belirsiz kutular zaten yok; belirsiz görüntüler veri setinde yok)."""
    man = _manifest(ds)
    items = []
    for p in sorted((ds / sp / "images").glob("*.png")) + sorted((ds / sp / "images").glob("*.jpg")):
        gt = _labels(ds / sp / "labels" / f"{p.stem}.txt", GROUND_W, GROUND_H)
        m = man.get(f"{sp}/images/{p.name}")
        gm = [b for b in m["boxes"] if not b["uncertain"]] if m else [{}] * len(gt)
        assert len(gm) == len(gt), p
        items.append({"path": p, "gt": gt, "gt_meta": gm, "meta": m or {}, "ignore": [],
                      "thermal": ds / sp / "thermal" / p.name, "depth": ds / sp / "depth" / p.name})
    return items


def aerial_sensor_paths(ds, sp, p, m):
    """Yeni test: termal/derinlik veri setinin yanında. Eski test: termal V3 ham verisinde, derinlik YOK."""
    if (ds / sp / "thermal" / p.name).exists():
        return ds / sp / "thermal" / p.name, ds / sp / "depth" / p.name
    run = m["light"] if m["world"] == "sevde" else m["world"]
    return V3_PROJECT / "data/raw" / run / "aerial/thermal" / p.name, None


def load_aerial(ds, sp):
    """Hava: gt = manifest kutuları. Belirsiz (<12 px) kutular ve dünyanın 3 SABİT kazazedesi (her Sevde karesinde aynı
    yerde) yok sayılan bölge: oraya düşen tespit/aday ne doğru ne yanlış sayılır (V3 raporundaki ana ölçütle aynı)."""
    man = _manifest(ds)
    items = []
    for p in sorted((ds / sp / "images").glob("*.png")):
        m = man[f"{sp}/images/{p.name}"]
        gt, gm, ign = [], [], []
        for b in m["boxes"]:
            if b["uncertain"] or b.get("kind") == "dunya_kazazedesi_marcus":
                ign.append(b["bbox"])
            else:
                gt.append(b["bbox"])
                gm.append(b)
        th, dp = aerial_sensor_paths(ds, sp, p, m)
        items.append({"path": p, "gt": gt, "gt_meta": gm, "meta": m, "ignore": ign, "thermal": th, "depth": dp})
    return items


def read_thermal_k(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.01


def read_depth_m(p):
    if p is None or not Path(p).exists():
        return None
    d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    d[d <= 0] = np.nan
    return d


def thermal_candidates_from(t):
    """Hava termal adayları (V3 ile aynı tanım): >300 K pikseller; 9 px (~0.5 m) içindeki parçalar tek aday, >= 6 px."""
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
                    "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    "human_band_frac": float(np.mean((vals >= HUMAN_BAND[0]) & (vals <= HUMAN_BAND[1]))),
                    "mask_idx": (ys, xs)})
    return out
