"""Etiketleme ve sahne geometrisi (yalniz veri uretimi/degerlendirme icin)."""
import json
import math

import cv2
import numpy as np

from paths import THERMAL_CALIBRATION

THERMAL = json.loads(THERMAL_CALIBRATION.read_text())   # fuzyon projesinden kopyalanan kalibrasyon
BAND = THERMAL["human_band_k"]          # ham veriden turetilmis insan bandi [K]
SCALE = 0.01                             # L16 * 0.01 = K (dogrulandi)
MIN_COMPONENT_PX = 5
UNCERTAIN_PX = 20                        # Esra: <20 px maske "uncertain"
FX = FY = 320 / (2 * math.tan(1.3962634 / 2))
CX, CY = 160.0, 120.0

# Kazazede govde merkezleri (mesh AABB merkezi, dunya koordinati) ve model pozlari. Yalniz degerlendirme/analiz.
VICTIMS = {
    "victim_01": {"origin": (9.5267, -11.5739, 0.0999), "body_center": (9.5296, -10.687, 0.2933)},
    "victim_02": {"origin": (-11.7829, -10.2277, 0.0999), "body_center": (-11.78, -9.3408, 0.2934)},
    "victim_03": {"origin": (-8.5739, 9.7878, 0.1000), "body_center": (-8.571, 10.6747, 0.2934)},
}
BODY_AXIS_YAW = math.pi / 2              # yatan kazazede govdesi dunya +y ekseni boyunca uzanir


def human_mask(thermal_raw):
    k = thermal_raw.astype(np.float32) * SCALE
    return ((k >= BAND[0]) & (k <= BAND[1])).astype(np.uint8)


def victim_boxes(thermal_raw, depth):
    """Gorunur kazazede pikselleri -> kutular [x1,y1,x2,y2] (dislayici), piksel sayisi, medyan derinlik.
    Enkazla bolunmus parcalar birlestirilir (yakin + benzer derinlik)."""
    mask = human_mask(thermal_raw)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    parts = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < MIN_COMPONENT_PX:
            continue
        d = depth[lab == i]
        d = d[np.isfinite(d) & (d > 0.1) & (d < 30)]
        parts.append([x, y, x + w, y + h, float(np.median(d)) if d.size else float("nan"), a])
    merged = True
    while merged:
        merged = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i], parts[j]
                gap = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
                if gap <= 12 and (not np.isfinite(a[4]) or not np.isfinite(b[4]) or abs(a[4] - b[4]) < 1.0):
                    parts[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]),
                                np.nanmedian([a[4], b[4]]), a[5] + b[5]]
                    del parts[j]
                    merged = True
                    break
            if merged:
                break
    return [{"bbox": [int(p[0]), int(p[1]), int(p[2]), int(p[3])], "pixels": int(p[5]),
             "depth_m": None if not np.isfinite(p[4]) else round(float(p[4]), 3),
             "uncertain": p[5] < UNCERTAIN_PX} for p in parts]


def view_geometry(cam_xyz, cam_yaw, victim):
    """Kameranin kazazedeye gore mesafe ve acilari (yalniz analiz)."""
    bx, by, bz = VICTIMS[victim]["body_center"]
    dx, dy = bx - cam_xyz[0], by - cam_xyz[1]
    dist = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx)
    off_axis = math.degrees((bearing - cam_yaw + math.pi) % (2 * math.pi) - math.pi)   # goruntu merkezinden sapma
    rel = (bearing - BODY_AXIS_YAW) % math.pi
    body_view_deg = math.degrees(min(rel, math.pi - rel))   # 0: bas/ayak yonunden, 90: yandan
    return {"distance_m": round(dist, 3), "off_axis_deg": round(off_axis, 1),
            "body_view_angle_deg": round(body_view_deg, 1)}


def to_yolo(bbox, w=320, h=240):
    x1, y1, x2, y2 = bbox
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
