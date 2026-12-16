#!/usr/bin/env python3
"""Veri toplama: kara (yer) kamerası 320x240 + hava kamerası 640x640, aynı sahnelerden.

Kullanım (Gazebo ilgili dünyayla açıkken):
  python collect.py --light normal   --scenes 300 --seed 101
  python collect.py --light los      --scenes 100 --seed 202
  python collect.py --light karanlik --scenes 100 --seed 303
  python collect.py --light normal --world-tag dunyaB_esra_v6  --all-test --scenes 70 --seed 404   (görülmemiş dünya)
  python collect.py --light normal --world-tag dunyaC_senaryoA --all-test --scenes 70 --seed 505   (görülmemiş dünya)

Senaryolar (her insan için kayıt edilir, değerlendirmede kırılım):
  ortulme: acik | levha (eğik beton levha) | enkaz_kenari (mevcut enkazın kısmen altında) |
           kismi (gömme blok: YALNIZ baş / YALNIZ bacak / YALNIZ kol-yan taraf / oturanda yalnız üst gövde-baş görünür) |
           golge (yanındaki duvar parçası gövdeye gölge düşürür)
  poz: sirtustu | yuzustu | yan_sol | yan_sag (yatan modeller) | oturan
  kiyafet: orijinal | kirmizi | yesil (yalnız train/val) | toz (beton tonunda, düşük kontrast; YALNIZ test)
  insana benzeyen cansız nesneler: kukla_gri, cuval, kutuk (tüm bölümler); kukla_ten, rulo_hali (YALNIZ test)
  dünya: Sevde'nin dünyası (3 ışık) + eğitimde kullanılmamış 2 enkaz dünyası (YALNIZ test)

Ayrım (eğitim/test karışmasın):
  * Harita 5 m hücrelere bölünür; her hücre tek bir bölüme (train/val/test) aittir (SPLIT_SEED ile sabit).
    Bir sahnedeki tüm insanlar, örtücüler ve sıcak tuzaklar o sahnenin bölümüne ait hücrelerdedir.
  * carlos modeli YALNIZ testte kullanılır (görülmemiş insan modeli). marcus ve sitting her bölümde, farklı yerlerde.
  * Dünyadaki 3 kazazedenin (victim_01..03) 3 m çevresine insan konmaz; test/val yer kareleri onları kadraja almaz.
  * Toplama sonrası build_dataset.py: konum ve içerik (piksel SHA-256 + 80x60 fark) tekilleştirmesi, V2 verisiyle çakışma.
Etiketler termal kameradan (insan bandı 298.29-312.25 K): yalnız GÖRÜNEN insan pikselleri kutulanır.
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aerial import AerialCam, pixel_to_world, world_to_pixel  # noqa: E402
from aerial import FX as AFX  # noqa: E402
from labels import VICTIMS, human_mask, victim_boxes  # noqa: E402
from paths import ROOT, rel  # noqa: E402
from rig import Rig  # noqa: E402
from scene import HUMANS, LIKE_OBJECTS, Scene, body_frame, body_points  # noqa: E402

SPLIT_SEED = 20261210
CELL = 5.0
BOUNDS = 14.0
# V4: tozlu kıyafet eğitime de girer; carlos (ve carlos_toz) yalnız testte (görülmemiş insan modeli)
_TV = ["marcus", "marcus_kirmizi", "marcus_yesil", "marcus_toz", "sitting", "sitting_kirmizi", "sitting_yesil",
       "sitting_toz"]
SPLIT_KINDS = {"train": _TV, "val": _TV, "test": ["marcus", "marcus_kirmizi", "marcus_toz", "sitting",
                                                  "sitting_kirmizi", "sitting_toz", "carlos", "carlos_toz"]}
POOL = {"marcus": 3, "sitting": 3, "carlos": 3, "marcus_kirmizi": 2, "marcus_yesil": 2, "marcus_toz": 3,
        "sitting_kirmizi": 2, "sitting_yesil": 2, "sitting_toz": 3, "carlos_toz": 2}
SPLIT_LIKES = {s: [k for k, v in LIKE_OBJECTS.items() if s in v[1]] for s in ("train", "val", "test")}
OCC_MODES = (["acik", "levha", "enkaz_kenari", "kismi", "golge"], [0.18, 0.15, 0.12, 0.38, 0.17])
GROUP_P = 0.3          # V4: birbirine yakın (1.0-1.8 m) birden fazla kazazede
LYING_POSES = (["sirtustu", "yuzustu", "yan_sol", "yan_sag"], [0.4, 0.24, 0.18, 0.18])
SUN_XY = (-0.5, -0.5)          # dünyadaki güneş yönü (direction -0.5 -0.5 -1): gölge bu yöne düşer
DIST_BANDS = {"yakin_1.5-3m": (1.5, 3.0), "orta_3-5m": (3.0, 5.0), "uzak_5-8m": (5.0, 8.0)}
GROUND_HFOV = 1.3962634
GFX = 160 / math.tan(GROUND_HFOV / 2)
AERIAL_MIN_PX = 6          # Sevde: hava kamerasında görünür >= 6 piksel
AERIAL_UNCERTAIN_PX = 12   # 6-12 piksel: belirsiz (eğitim/testten çıkarılır)
WORLD_VICTIM_XY = {k: v["body_center"][:2] for k, v in VICTIMS.items()}   # görülmemiş dünyalarda boşaltılır


def world_victim_pts():
    """Dünyanın sabit kazazedelerinin gövde boyunca noktaları (ayak-merkez-baş), yalnız merkez değil."""
    out = []
    for k in WORLD_VICTIM_XY:
        o, c = VICTIMS[k]["origin"][:2], VICTIMS[k]["body_center"][:2]
        out += [(o[0] + t * (c[0] - o[0]), o[1] + t * (c[1] - o[1])) for t in (-0.2, 0, 0.5, 1, 1.5, 2, 2.2)]
    return out


def cell_split():
    rng = random.Random(SPLIT_SEED)
    cells = [(i, j) for i in range(6) for j in range(6)]
    rng.shuffle(cells)
    out = {}
    for n, c in enumerate(cells):
        out[c] = "test" if n < 10 else ("val" if n < 15 else "train")
    return out


SPLITS = cell_split()


def cell_of(x, y):
    return (min(5, max(0, int((x + 15) // CELL))), min(5, max(0, int((y + 15) // CELL))))


class FreeMap:
    """Hava derinliğinden serbest zemin (derinlik >= 29.9 m: yukarıdan zemin görünüyor)."""

    def __init__(self, depth):
        self.free = (np.isfinite(depth) & (depth > 29.9)).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))      # ~0.3 m pay
        self.free_margin = cv2.erode(self.free, k)
        self.height = np.where(np.isfinite(depth), 30.0 - depth, 0.0)      # aşağı bakış: düzlemsel derinlik

    def h_at(self, x, y):
        u, v = world_to_pixel(x, y)
        u, v = int(round(u)), int(round(v))
        return float(self.height[v, u]) if 0 <= u < 640 and 0 <= v < 640 else 99.0

    def line_clear(self, a, b, skip_end=0.9, max_h=0.55):
        """Yer kamerasından (z=0.33) hedefe görüş hattı: yol üzerindeki engel yüksekliği <= max_h.
        Hedefin son skip_end metresi hariç (enkaz kenarındaki kişinin kendi örtüsü sayılmaz)."""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        for r in np.arange(0.3, max(0.3, d - skip_end), 0.1):
            t = r / d
            if self.h_at(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) > max_h:
                return False
        return True

    def at(self, x, y, margin=False):
        u, v = world_to_pixel(x, y)
        u, v = int(round(u)), int(round(v))
        if not (0 <= u < 640 and 0 <= v < 640):
            return False
        return bool((self.free_margin if margin else self.free)[v, u])


def ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def in_fov(cam_xy, cam_yaw, pt, half=math.radians(50), max_d=20.0):
    dx, dy = pt[0] - cam_xy[0], pt[1] - cam_xy[1]
    return math.hypot(dx, dy) < max_d and abs(ang(math.atan2(dy, dx) - cam_yaw)) < half


def split_cells(split):
    return [c for c, s in SPLITS.items() if s == split]


def free_point(rng, fm, split, others, min_d=2.0, margin=0.5):
    for _ in range(200):
        ci, cj = rng.choice(split_cells(split))
        x = -15 + ci * CELL + rng.uniform(margin, CELL - margin)
        y = -15 + cj * CELL + rng.uniform(margin, CELL - margin)
        if abs(x) > BOUNDS or abs(y) > BOUNDS or not fm.at(x, y, margin=True):
            continue
        if any(math.hypot(x - o[0], y - o[1]) < min_d for o in others):
            continue
        if any(math.hypot(x - vx, y - vy) < 3.0 for vx, vy in WORLD_VICTIM_XY.values()):
            continue
        return x, y
    return None


def sample_human(rng, fm, split, kind, mode, pose, others, near=None, other_pts=()):
    cells = split_cells(split)
    for _ in range(400):
        if near is not None:            # yakın grup: ilk kişinin merkezinden 1.0-1.8 m
            r_, a_ = rng.uniform(1.0, 1.8), rng.uniform(-math.pi, math.pi)
            x, y = near[0] + r_ * math.cos(a_), near[1] + r_ * math.sin(a_)
        else:
            ci, cj = rng.choice(cells)
            x = -15 + ci * CELL + rng.uniform(0.3, CELL - 0.3)
            y = -15 + cj * CELL + rng.uniform(0.3, CELL - 0.3)
        yaw = rng.uniform(-math.pi, math.pi)
        pts = body_points(kind, x, y, yaw, pose=pose)
        if any(abs(px) > BOUNDS or abs(py) > BOUNDS or SPLITS[cell_of(px, py)] != split for px, py in pts):
            continue
        cx, cy = np.mean(pts, axis=0)
        if any(math.hypot(cx - vx, cy - vy) < 3.0 for vx, vy in WORLD_VICTIM_XY.values()):
            continue
        if near is None and any(math.hypot(cx - o[0], cy - o[1]) < 3.0 for o in others):
            continue
        if near is not None and any(math.hypot(px - q[0], py - q[1]) < 0.45 for px, py in pts for q in other_pts):
            continue                    # gövdeler üst üste binmesin
        nonfree = sum(not fm.at(px, py) for px, py in pts) / len(pts)
        if mode != "enkaz_kenari" and not all(fm.at(px, py, margin=True) for px, py in pts):
            continue
        if mode == "enkaz_kenari" and not (0.25 <= nonfree <= 0.6):
            continue
        extra = {}
        if mode == "golge":
            # güneş -x,-y yönüne ışıdığından gölge o yöne düşer: panel gövdenin +x,+y tarafında, ~1.1 m yükseklikteki
            # kenarının gölgesi gövde merkezine gelir (yatay kayma = yükseklik x 0.707)
            sx_, sy_ = cx + 0.7071 * 0.8, cy + 0.7071 * 0.8
            ends = [(sx_ + d * 0.7071, sy_ - d * 0.7071) for d in (-1.2, -0.6, 0, 0.6, 1.2)]
            if not all(abs(ex) < BOUNDS and abs(ey) < BOUNDS and fm.at(ex, ey, margin=True) for ex, ey in ends):
                continue
            if any(min(math.hypot(px - ex, py - ey) for ex, ey in ends) < 0.35 for px, py in pts):
                continue
            extra = {"shade_xy": [round(sx_, 3), round(sy_, 3)], "shade_yaw": round(-math.pi / 4, 4)}
        return {"kind": kind, "pose": pose, "clothing": HUMANS[kind]["clothing"], "x": round(x, 3),
                "y": round(y, 3), "yaw": round(yaw, 4), "occlusion": mode,
                "center": [round(float(cx), 3), round(float(cy), 3)], "nonfree_body_fraction": round(nonfree, 2),
                **extra}
    return None


def block_for(rng, h, free_blocks):
    """Gömme bloğu: gövdenin çoğunu örter, yalnız bir bölgesi dışarıda kalır. Bölge ve blok pozu döner."""
    f = body_frame(h["kind"], h["x"], h["y"], h["yaw"], h["pose"])
    ax, lat, L = f["axis"], f["lat"], f["length"]
    if HUMANS[h["kind"]]["pose_kind"] == "oturan":
        region, bi, t_c, off = "yalniz_ust_govde_bas", 3, 0.30, 0.0
    else:
        opts = ["yalniz_bas", "yalniz_bacak", "yalniz_kol_yan"]
        region = rng.choice(opts)
        if region == "yalniz_bas":
            bi, t_c, off = rng.choice([0, 1]), L - 0.40 - 0.675, 0.0
        elif region == "yalniz_bacak":
            bi, t_c, off = rng.choice([0, 1]), 0.60 + 0.675, 0.0
        else:
            bi, t_c, off = 2, L / 2, rng.choice([-1, 1]) * 0.2
    if bi not in free_blocks:
        alt = [b for b in free_blocks if (b in (0, 1)) == (bi in (0, 1))]
        if not alt:
            return None
        bi = alt[0]
    bx = f["foot"][0] + t_c * ax[0] + off * lat[0]
    by = f["foot"][1] + t_c * ax[1] + off * lat[1]
    vis_dir = {"yalniz_bas": ax, "yalniz_bacak": (-ax[0], -ax[1]),
               "yalniz_kol_yan": (-lat[0] * np.sign(off), -lat[1] * np.sign(off)) if off else None,
               "yalniz_ust_govde_bas": None}[region]
    return {"idx": bi, "x": round(bx, 3), "y": round(by, 3), "yaw": round(math.atan2(ax[1], ax[0]), 4),
            "region": region, "covers": f'{h["kind"]}#{h["idx"]}',
            "visible_dir": None if vis_dir is None else [round(float(vis_dir[0]), 3), round(float(vis_dir[1]), 3)]}


def plan_scene(rng, fm, split, sid):
    n_h = rng.choice([0, 1, 2, 2, 3, 3, 4])         # V4: 0 = kazazede bulunmayan sahne
    group = n_h >= 2 and rng.random() < GROUP_P
    humans, centers, used = [], [], {}
    free_blocks, shades = [0, 1, 2, 3], 0
    for hi_ in range(n_h):
        kind = rng.choice(SPLIT_KINDS[split])
        if used.get(kind, 0) >= POOL[kind]:
            continue
        mode = rng.choices(*OCC_MODES)[0]
        if mode == "golge" and shades >= 2:
            mode = "acik"
        pose = "oturan" if HUMANS[kind]["pose_kind"] == "oturan" else rng.choices(*LYING_POSES)[0]
        if mode == "kismi" and pose.startswith("yan"):
            pose = rng.choice(["sirtustu", "yuzustu"])       # yan yatan gövde (0.8 m) gömme bloğunu (0.55 m) aşar
        near = humans[0]["center"] if group and humans else None
        if near is not None and mode == "golge":
            mode = "acik"
        opts = [body_points(o["kind"], o["x"], o["y"], o["yaw"], pose=o["pose"]) for o in humans] if near else []
        opts = [p for ps in opts for p in ps]
        h = sample_human(rng, fm, split, kind, mode, pose, centers, near, opts)
        if h is None and mode in ("enkaz_kenari", "golge"):
            h = sample_human(rng, fm, split, kind, "levha", pose, centers, near, opts)
        if h is None and near is not None:
            continue
        if h is None:
            continue
        h["idx"] = used.get(kind, 0)
        if h["occlusion"] == "kismi":
            b = block_for(rng, h, free_blocks)
            if b is None:
                h["occlusion"] = "acik"
            else:
                free_blocks.remove(b["idx"])
                h["block"] = b
                h["visible_region"] = b["region"]
        if h["occlusion"] == "golge":
            h["shade_idx"] = shades
            shades += 1
        used[kind] = h["idx"] + 1
        centers.append(h["center"])
        humans.append(h)
    if group and len(humans) >= 2:
        for h in humans:
            h["yakin_grup"] = True
    occs = []
    for h in humans:
        if h["occlusion"] != "levha":
            continue
        pts = body_points(h["kind"], h["x"], h["y"], h["yaw"], pose=h["pose"])
        t = rng.uniform(0.15, 0.85)
        k = t * (len(pts) - 1)
        p0, p1 = pts[int(k)], pts[min(len(pts) - 1, int(k) + 1)]
        ox, oy = p0[0] + (p1[0] - p0[0]) * (k - int(k)), p0[1] + (p1[1] - p0[1]) * (k - int(k))
        sx, sy, sz = Scene.OCC_SIZES[len(occs) % len(Scene.OCC_SIZES)]
        tilt = rng.uniform(0.35, 0.7) * rng.choice([-1, 1])
        top = 0.75 if h["kind"].startswith("sitting") else (0.6 if h["pose"].startswith("yan") else 0.3)
        hz = abs(0.5 * sy * math.sin(tilt)) + sz / 2 + (top - 0.3) * 0.5
        occs.append({"idx": len(occs), "x": round(ox, 3), "y": round(oy, 3), "z": round(hz, 3),
                     "yaw": round(h["yaw"] + rng.uniform(-0.5, 0.5), 4),
                     "tilt": round(tilt, 3), "covers": f'{h["kind"]}#{h["idx"]}',
                     "body_fraction_position": round(t, 2), "size": [sx, sy, sz]})
        if len(occs) >= 4:
            break
    taken = centers + [h["shade_xy"] for h in humans if "shade_xy" in h]
    decoys = []
    for d in range(rng.choice([0, 0, 1, 1, 2])):
        p = free_point(rng, fm, split, taken)
        if p:
            decoys.append({"x": round(p[0], 3), "y": round(p[1], 3), "yaw": round(rng.uniform(-math.pi, math.pi), 3),
                           "idx": d})
            taken.append(p)
    likes = []
    kinds_ = SPLIT_LIKES[split][:]
    rng.shuffle(kinds_)
    for lk in kinds_[:rng.choice([0, 1, 1, 2, 2])]:
        p = free_point(rng, fm, split, taken, min_d=2.5)
        if p:
            likes.append({"kind": lk, "x": round(p[0], 3), "y": round(p[1], 3),
                          "yaw": round(rng.uniform(-math.pi, math.pi), 3)})
            taken.append(p)
    obst = scene_points(humans, decoys, likes)
    views = []
    for hi, h in enumerate(humans):
        band = rng.choice(list(DIST_BANDS))
        v = sample_view(rng, fm, split, h, band, humans, obst)
        if v:
            v["target"] = hi
            views.append(v)
    for li, lo in enumerate(likes):
        if rng.random() < 0.8:
            v = sample_negative(rng, fm, split, humans, obst, target=lo)
            if v:
                v["like_target"] = li
                views.append(v)
    for di, dc in enumerate(decoys):        # V4: sıcak cansız kutuya bakış
        if rng.random() < 0.5:
            v = sample_negative(rng, fm, split, humans, obst, target={**dc, "kind": "sicak_kutu"})
            if v:
                v["decoy_target"] = di
                views.append(v)
    if rng.random() < 0.5:
        v = sample_negative(rng, fm, split, humans, obst)
        if v:
            views.append(v)
    return {"scene": sid, "split": split, "humans": humans, "occluders": occs, "decoys": decoys, "likes": likes,
            "views": views}


def scene_points(humans, decoys, likes):
    """Kameranın 1 m'den yakın konamayacağı noktalar: tüm gövde noktaları, bloklar, gölge panelleri, nesneler."""
    pts = world_victim_pts()
    for h in humans:
        pts += body_points(h["kind"], h["x"], h["y"], h["yaw"], pose=h["pose"])
        if "block" in h:
            pts.append((h["block"]["x"], h["block"]["y"]))
        if "shade_xy" in h:
            pts += [(h["shade_xy"][0] + d * 0.7071, h["shade_xy"][1] - d * 0.7071) for d in (-1.2, -0.6, 0, 0.6, 1.2)]
    for d in decoys:
        pts.append((d["x"], d["y"]))
    for l in likes:
        pts += [(l["x"] - t * math.sin(l["yaw"]), l["y"] + t * math.cos(l["yaw"])) for t in (0, 0.6, 1.2, 1.8)]
    return pts


def near_any(p, pts, r=1.0):
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in pts)


def human_pts(humans):
    out = world_victim_pts()
    for h in humans:
        out += body_points(h["kind"], h["x"], h["y"], h["yaw"], pose=h["pose"])
    return out


def body_axis(h):
    f = body_frame(h["kind"], h["x"], h["y"], h["yaw"], h.get("pose", "sirtustu"))
    return math.atan2(f["axis"][1], f["axis"][0])


def sample_view(rng, fm, split, h, band, humans, obst):
    lo, hi = DIST_BANDS[band]
    cx, cy = h["center"]
    vis = (h.get("block") or {}).get("visible_dir")
    for _ in range(400):
        d = rng.uniform(lo, hi)
        a = rng.uniform(-math.pi, math.pi)
        if vis is not None and abs(ang(a - math.atan2(vis[1], vis[0]))) > math.radians(60):
            continue                     # kısmi: yalnız görünen bölgenin tarafından bakılır
        if "shade_xy" in h and abs(ang(a - math.atan2(h["shade_xy"][1] - cy, h["shade_xy"][0] - cx))) < math.radians(75):
            continue                     # gölge paneli kamera ile insan arasında kalmasın
        px, py = cx + d * math.cos(a), cy + d * math.sin(a)
        if abs(px) > BOUNDS or abs(py) > BOUNDS or not fm.at(px, py, margin=True):
            continue
        if near_any((px, py), obst):
            continue
        if not fm.line_clear((px, py), (cx, cy)):
            continue
        yaw = ang(math.atan2(cy - py, cx - px) + math.radians(rng.uniform(-28, 28)))
        if split != "train" and any(in_fov((px, py), yaw, v) for v in WORLD_VICTIM_XY.values()):
            continue
        rel_ = (a - body_axis(h)) % math.pi
        body_view = math.degrees(min(rel_, math.pi - rel_))     # 0: baş/ayak yönünden, 90: yandan
        return {"cam": [round(px, 3), round(py, 3), 0.33, round(yaw, 4)], "distance_band": band,
                "distance_m": round(d, 2), "body_view_angle_deg": round(body_view, 1),
                "off_axis_deg": round(math.degrees(ang(yaw - math.atan2(cy - py, cx - px))), 1)}
    return None


def sample_negative(rng, fm, split, humans, obst, target=None):
    """İnsansız görüntü. target: insana benzeyen nesneye 1.5-6 m'den bakış; yoksa enkaza bakış (zor negatif)."""
    cells = split_cells(split)
    pts = human_pts(humans)
    for _ in range(400):
        if target is not None:
            d, a = rng.uniform(1.5, 6.0), rng.uniform(-math.pi, math.pi)
            px, py = target["x"] + d * math.cos(a), target["y"] + d * math.sin(a)
            if abs(px) > BOUNDS or abs(py) > BOUNDS or not fm.at(px, py, margin=True):
                continue
            if not fm.line_clear((px, py), (target["x"], target["y"]), skip_end=0.5):
                continue
            yaw = ang(math.atan2(target["y"] - py, target["x"] - px) + math.radians(rng.uniform(-20, 20)))
            hit = None
        else:
            ci, cj = rng.choice(cells)
            px, py = -15 + ci * CELL + rng.uniform(0, CELL), -15 + cj * CELL + rng.uniform(0, CELL)
            if abs(px) > BOUNDS or abs(py) > BOUNDS or not fm.at(px, py, margin=True):
                continue
            best = None
            for _ in range(12):
                yaw = rng.uniform(-math.pi, math.pi)
                hit = next((r for r in np.arange(1.0, 6.5, 0.25)
                            if not fm.at(px + r * math.cos(yaw), py + r * math.sin(yaw))), None)
                if hit is not None and 2.0 <= hit <= 6.0:
                    best = (yaw, float(hit))
                    break
            if best is None:
                best = (rng.uniform(-math.pi, math.pi), None)
            yaw, hit = best
        if near_any((px, py), obst) or any(in_fov((px, py), yaw, p, half=math.radians(52), max_d=30.0)
                                            for p in pts):
            continue
        v = {"cam": [round(px, 3), round(py, 3), 0.33, round(yaw, 4)], "negative": True,
             "clutter_hit_m": None if hit is None else round(hit, 2)}
        if target is not None:
            v["negative_type"] = f"benzer_nesne_{target['kind']}"
            v["distance_m"] = round(d, 2)
        else:
            v["negative_type"] = "enkaz_2-6m" if hit is not None else "genel"
        return v
    return None


def ground_project(cam, xy, z=0.2):
    """Yer kamerası (yaw, z=0.33) için dünya noktasının yatay piksel konumu (u) ve uzaklığı."""
    dx, dy = xy[0] - cam[0], xy[1] - cam[1]
    fwd = dx * math.cos(cam[3]) + dy * math.sin(cam[3])
    left = -dx * math.sin(cam[3]) + dy * math.cos(cam[3])
    if fwd <= 0.1:
        return None
    return 159.5 - GFX * left / fwd, fwd


def merge_same_person(boxes, uncertain_px):
    """Örtücüyle bölünen aynı kişinin parçalarını tek kutuda birleştirir (bir kişi = bir kutu)."""
    merged, out = {}, []
    for b in boxes:
        if b.get("who") is None:
            out.append(b)
            continue
        m = merged.get(b["who"])
        if m is None:
            merged[b["who"]] = dict(b)
            out.append(merged[b["who"]])
        else:
            m["bbox"] = [min(m["bbox"][0], b["bbox"][0]), min(m["bbox"][1], b["bbox"][1]),
                         max(m["bbox"][2], b["bbox"][2]), max(m["bbox"][3], b["bbox"][3])]
            m["pixels"] += b["pixels"]
            m["parts"] = m.get("parts", 1) + 1
            m["uncertain"] = m["pixels"] < uncertain_px
    return out


def assign_ground(boxes, cam, humans):
    """Her kutuyu en yakın izdüşümlü insana bağlar (yalnız değerlendirme kırılımı için)."""
    cands = [(f'{h["kind"]}#{h["idx"]}', h["kind"], h["center"]) for h in humans]
    cands += [(k, "dunya_kazazedesi_marcus", v) for k, v in WORLD_VICTIM_XY.items()]
    for b in boxes:
        bc = (b["bbox"][0] + b["bbox"][2]) / 2
        best = None
        for tag, kind, c in cands:
            p = ground_project(cam, c)
            if p is None:
                continue
            du = abs(p[0] - bc)
            if best is None or du < best[0]:
                best = (du, tag, kind)
        b["who"], b["kind"] = (best[1], best[2]) if best and best[0] < 60 else (None, "bilinmiyor")
    return merge_same_person(boxes, 20)


def assign_aerial(boxes, humans):
    cands = [(f'{h["kind"]}#{h["idx"]}', h["kind"], h["center"]) for h in humans]
    cands += [(k, "dunya_kazazedesi_marcus", v) for k, v in WORLD_VICTIM_XY.items()]
    for b in boxes:
        bu, bv = (b["bbox"][0] + b["bbox"][2]) / 2, (b["bbox"][1] + b["bbox"][3]) / 2
        best = min(((math.hypot(world_to_pixel(*c)[0] - bu, world_to_pixel(*c)[1] - bv), t, k) for t, k, c in cands))
        b["who"], b["kind"] = (best[1], best[2]) if best[0] < 30 else (None, "bilinmiyor")
    return merge_same_person(boxes, AERIAL_UNCERTAIN_PX)


def aerial_boxes(thermal_raw, depth):
    bs = victim_boxes(thermal_raw, depth)
    out = []
    for b in bs:
        if b["pixels"] < 3:             # tek tük piksel: kenar örneklemesi
            continue
        b["uncertain"] = b["pixels"] < AERIAL_UNCERTAIN_PX
        out.append(b)
    return out


def yolo_line(bbox, w, h):
    x1, y1, x2, y2 = bbox
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def depth_mm(d):
    """Derinlik (m, float) -> 16-bit mm PNG; geçersiz/sonsuz = 0."""
    d = np.where(np.isfinite(d) & (d > 0), d, 0.0)
    return np.clip(d * 1000.0, 0, 65535).astype(np.uint16)


def sha(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def box_contrast(rgb, mask, bbox, ring=6):
    """Görünür insan pikselleri ile kutunun çevresindeki halka arasındaki parlaklık farkı (0-1). Düşük = düşük kontrast."""
    g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    inner = np.zeros_like(mask, bool)
    inner[max(0, y1):y2 + 1, max(0, x1):x2 + 1] = True
    hm = inner & (mask > 0)
    outer = np.zeros_like(mask, bool)
    outer[max(0, y1 - ring):min(H, y2 + ring + 1), max(0, x1 - ring):min(W, x2 + ring + 1)] = True
    bg = outer & ~inner & (mask == 0)
    if hm.sum() < 3 or bg.sum() < 3:
        return None
    return round(float(abs(g[hm].mean() - g[bg].mean()) / 255.0), 4)


def attach(boxes, plan, rgb, mask):
    hum = {f'{h["kind"]}#{h["idx"]}': h for h in plan["humans"]}
    for b in boxes:
        b["contrast"] = box_contrast(rgb, mask, b["bbox"])
        h = hum.get(b.get("who"))
        if h:
            b.update({"pose": h["pose"], "clothing": h["clothing"], "occlusion": h["occlusion"],
                      "visible_region": h.get("visible_region"),
                      "yakin_grup": bool(h.get("yakin_grup"))})
    return boxes


def place(sc, plan, keep):
    sc.clear(keep=keep)
    for h in plan["humans"]:
        sc.put_human(h["kind"], h["idx"], h["x"], h["y"], h["yaw"], h["pose"])
        if "block" in h:
            b = h["block"]
            sc.put_block(b["idx"], b["x"], b["y"], b["yaw"])
        if "shade_idx" in h:
            sc.put_shade(h["shade_idx"], h["shade_xy"][0], h["shade_xy"][1], h["shade_yaw"])
    for o in plan["occluders"]:
        sc.put_occluder(o["idx"], o["x"], o["y"], o["z"], o["yaw"], o["tilt"])
    for d in plan["decoys"]:
        n, size, t = sc.put_decoy(d["idx"], d["x"], d["y"], d["yaw"])
        d.update({"size": size, "temperature_k": t})
    for l in plan["likes"]:
        sc.put_like(l["kind"], l["x"], l["y"], l["yaw"])


def main():
    global WORLD_VICTIM_XY
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True, choices=["normal", "los", "karanlik"])
    ap.add_argument("--world-tag", default="sevde")
    ap.add_argument("--all-test", action="store_true", help="eğitimde kullanılmamış dünya: tüm sahneler test")
    ap.add_argument("--scenes", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "data/raw"))
    ap.add_argument("--max-new", type=int, default=0,
                    help=">0: bu kadar yeni sahneden sonra çık (Gazebo uzun çalışınca yavaşlıyor; sürücü yeniden başlatır)")
    a = ap.parse_args()
    run = "v4_" + (a.light if a.world_tag == "sevde" else a.world_tag)      # V3 kimlikleriyle çakışmasın
    if a.all_test:
        for c in SPLITS:
            SPLITS[c] = "test"
        WORLD_VICTIM_XY = {}            # bu dünyalarda Sevde'nin 3 kazazedesi yok
    out = Path(a.out) / run
    for sub in ("ground/images", "ground/labels", "ground/masks", "ground/thermal", "ground/depth", "aerial/images",
                "aerial/labels", "aerial/masks", "aerial/thermal", "aerial/depth"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rig = Rig(ROOT / "logs")
    cam = AerialCam(ROOT / "logs", node=rig.node)
    kinds = sorted({k for s in (["test"] if a.all_test else ["train", "val", "test"]) for k in SPLIT_KINDS[s]})
    likes = sorted({k for s in (["test"] if a.all_test else ["train", "val", "test"]) for k in SPLIT_LIKES[s]})
    sc = Scene({k: POOL[k] for k in kinds}, like_kinds=likes)
    # önceki (yarıda kalmış) çalışmadan sahnede kalmış olabilecek tüm havuz nesnelerini park noktasına al
    sc.active |= {n for ns in sc.humans.values() for n in ns} | {n for n, *_ in sc.occ + sc.blocks + sc.shades
                                                                  + sc.decoys} | set(sc.likes.values())
    sc.clear()
    fpath = ROOT / f"data/free_mask_depth_{a.world_tag}.npy"
    if not fpath.exists():
        if a.light != "normal":
            raise SystemExit("Önce normal ışıkta çalıştırın (serbest zemin haritası).")
        f0 = cam.grab(allow_same=True)
        np.save(fpath, f0["depth"])
        cv2.imwrite(str(ROOT / f"data/aerial_bos_sahne_{a.world_tag}.png"), f0["rgb"])
    fm = FreeMap(np.load(fpath))
    rng = random.Random(a.seed)
    splits = ["test"] * a.scenes if a.all_test else rng.choices(["train", "val", "test"], [0.55, 0.15, 0.30],
                                                                  k=a.scenes)
    meta_g = open(out / "ground/meta.jsonl", "a")
    meta_a = open(out / "aerial/meta.jsonl", "a")
    meta_s = open(out / "scenes.jsonl", "a")
    done = {json.loads(l)["scene"] for l in open(out / "scenes.jsonl")} if (out / "scenes.jsonl").stat().st_size else set()
    base = {"light": a.light, "world": a.world_tag}
    t0 = time.time()
    n_new = 0
    for k, split in enumerate(splits):
        sid = f"{run}_{k:04d}"
        plan = plan_scene(rng, fm, split, sid)          # plan her durumda çekilir (tohum dizisi sabit kalsın)
        if sid in done:
            continue
        if a.max_new and n_new >= a.max_new:
            print("PARCA_BITTI", run, k, flush=True)
            cam.close()
            rig.close()
            return
        n_new += 1
        keep = {sc.humans[h["kind"]][h["idx"]] for h in plan["humans"]}
        keep |= {sc.occ[o["idx"]][0] for o in plan["occluders"]}
        keep |= {sc.decoys[d["idx"]][0] for d in plan["decoys"]}
        keep |= {sc.blocks[h["block"]["idx"]][0] for h in plan["humans"] if "block" in h}
        keep |= {sc.shades[h["shade_idx"]][0] for h in plan["humans"] if "shade_idx" in h}
        keep |= {sc.likes[l["kind"]] for l in plan["likes"]}
        try:
            place(sc, plan, keep)
        except RuntimeError as e:                       # simülasyon poz komutuna yanıt vermedi: sahne atlanır
            print("SAHNE_ATLANDI", sid, e, flush=True)
            sc.active |= keep
            try:
                sc.clear()
            except RuntimeError:
                pass
            continue
        af = cam.grab()
        rec_a = {"id": f"A_{sid}", "scene": sid, "split": split, **base}
        if af is None:
            rec_a["rejected"] = cam.reject_reason
        else:
            mask = human_mask(af["thermal_raw"])
            boxes = attach(assign_aerial(aerial_boxes(af["thermal_raw"], af["depth"]), plan["humans"]), plan,
                           af["rgb"], mask)
            fn = f"A_{sid}"
            cv2.imwrite(str(out / f"aerial/images/{fn}.png"), af["rgb"])
            cv2.imwrite(str(out / f"aerial/masks/{fn}.png"), mask * 255)
            cv2.imwrite(str(out / f"aerial/thermal/{fn}.png"), af["thermal_raw"].astype(np.uint16))
            cv2.imwrite(str(out / f"aerial/depth/{fn}.png"), depth_mm(af["depth"]))
            (out / f"aerial/labels/{fn}.txt").write_text("\n".join(yolo_line(b["bbox"], 640, 640) for b in boxes
                                                                    if not b["uncertain"]))
            warm = (af["thermal_raw"].astype(np.float32) * 0.01 > 300.0).astype(np.uint8)
            rec_a.update({"file": f"aerial/images/{fn}.png", "boxes": boxes, "rgb_sha256": sha(af["rgb"]),
                          "uncertain": any(b["uncertain"] for b in boxes), "stamp_s": af["stamp_s"],
                          "scene_set_sim_s": af["scene_set_sim_s"], "sensor_stamps_s": af["sensor_stamps_s"],
                          "decoys": plan["decoys"], "likes": plan["likes"],
                          "rgb_mean": round(float(af["rgb"].mean()), 1), "warm_px_over_300K": int(warm.sum())})
        meta_a.write(json.dumps(rec_a) + "\n")
        for vi, v in enumerate(plan["views"]):
            g = rig.grab(*v["cam"])
            if g is None and rig.reject_reason == "SET_POSE_FAILED":
                g = rig.grab(*v["cam"])
            fn = f"G_{sid}_{vi}"
            rec = {"id": fn, "scene": sid, "split": split, **base, **v}
            if g is None:
                rec["rejected"] = rig.reject_reason
                meta_g.write(json.dumps(rec) + "\n")
                continue
            mask = human_mask(g["thermal_raw"])
            boxes = attach(assign_ground(victim_boxes(g["thermal_raw"], g["depth"]), v["cam"], plan["humans"]),
                           plan, g["rgb"], mask)
            cv2.imwrite(str(out / f"ground/images/{fn}.png"), g["rgb"])
            cv2.imwrite(str(out / f"ground/masks/{fn}.png"), mask * 255)
            cv2.imwrite(str(out / f"ground/thermal/{fn}.png"), g["thermal_raw"].astype(np.uint16))
            cv2.imwrite(str(out / f"ground/depth/{fn}.png"), depth_mm(g["depth"]))
            (out / f"ground/labels/{fn}.txt").write_text("\n".join(yolo_line(b["bbox"], 320, 240) for b in boxes
                                                                   if not b["uncertain"]))
            tgt = plan["humans"][v["target"]] if "target" in v else None
            rec.update({"file": f"ground/images/{fn}.png", "boxes": boxes, "rgb_sha256": sha(g["rgb"]),
                        "uncertain": any(b["uncertain"] for b in boxes), "stamp_s": g["stamp_s"],
                        "pose_set_sim_s": g["pose_set_sim_s"], "sensor_stamps_s": g["sensor_stamps_s"],
                        "target_kind": tgt["kind"] if tgt else None,
                        "target_occlusion": tgt["occlusion"] if tgt else None,
                        "rgb_mean": round(float(g["rgb"].mean()), 1),
                        "near_depth_fraction_lt6m": round(float(np.mean((g["depth"] > 0.1) & (g["depth"] < 6.0))), 3)})
            meta_g.write(json.dumps(rec) + "\n")
        meta_s.write(json.dumps(plan) + "\n")
        for f in (meta_g, meta_a, meta_s):
            f.flush()
        if k % 10 == 0:
            el = time.time() - t0
            print(f"{k + 1}/{a.scenes} {sid} {split} insan={len(plan['humans'])} gorus={len(plan['views'])} "
                  f"{el:.0f}s", flush=True)
    sc.clear()
    print("BITTI", run, a.scenes, flush=True)
    cam.close()
    rig.close()


if __name__ == "__main__":
    main()
