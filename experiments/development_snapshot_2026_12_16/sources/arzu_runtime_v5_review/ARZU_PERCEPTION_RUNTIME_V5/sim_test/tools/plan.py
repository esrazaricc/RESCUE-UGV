#!/usr/bin/env python3
"""Senaryo rotalarini uretir, kinematik sinirlari ve carpismayi denetler, harita uzerinde onizleme cizer.

  python plan.py W1        -> plans/W1_<S>.png, plans/W1_plan.json
Carpisma: sasi merkezi etrafinda 0.45 m yaricapta, yukseklik haritasinda > 0.06 m hucre veya eklenen nesnenin
ayak izi olmamali. Yukseklik haritasi yalnizca planlama icindir (algilama/takip girdisi degildir).
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traj  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402
from scene_geom import object_footprints, victim_gt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, LIM = 0.1, 15.0
ROBOT_R = 0.45


def to_px(x, y, n):
    return int((x + LIM) / RES), int(n - 1 - (y + LIM) / RES)


def main():
    wtag = sys.argv[1]
    sc = SCENARIOS[wtag]
    hmap = np.load(ROOT / f"maps/{wtag}_height.npy")
    n = hmap.shape[0]
    occ = np.nan_to_num(hmap, nan=0.0) > 0.06
    base = cv2.imread(str(ROOT / f"maps/{wtag}_rgb.png"))
    out = {}
    (ROOT / "plans").mkdir(exist_ok=True)
    for sk, s in sc["starts"].items():
        tr = traj.generate(s["start"], s["cmds"])
        lim = traj.check_limits(tr)
        fps = object_footprints(s)
        # carpisma denetimi
        coll = []
        yy, xx = np.mgrid[0:n, 0:n]
        for t, x, y, th in tr[::20]:
            ix, iy = int((x + LIM) / RES), int((y + LIM) / RES)
            r = int(ROBOT_R / RES) + 1
            win = occ[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1]
            wy, wx = np.nonzero(win)
            if len(wy):
                d = np.hypot((wx + max(0, ix - r)) * RES - LIM - x, (wy + max(0, iy - r)) * RES - LIM - y)
                if (d <= ROBOT_R).any():
                    coll.append(("map", round(t, 2), round(x, 2), round(y, 2)))
            for name, pts, rad in fps:
                for px, py in pts:
                    if math.hypot(px - x, py - y) < ROBOT_R + rad:
                        coll.append((name, round(t, 2), round(x, 2), round(y, 2)))
                        break
        img = base.copy()
        for name, pts, rad in fps:
            col = (0, 0, 255) if name.startswith("victim") else ((0, 165, 255) if "decoy" in name or "sicak" in name
                                                                 else (255, 255, 0))
            for px, py in pts:
                cv2.circle(img, to_px(px, py, n), max(1, int(rad / RES)), col, 1)
        for wv in sc["world_victims"]:
            cv2.circle(img, to_px(*wv["center"][:2], n), 6, (0, 0, 180), 2)
        for t, x, y, th in tr[::10]:
            cv2.circle(img, to_px(x, y, n), 1, (0, 255, 0), -1)
        for t, x, y, th in tr[::300]:
            p = to_px(x, y, n)
            for a in (th - 0.698, th + 0.698):
                cv2.line(img, p, to_px(x + 6 * math.cos(a), y + 6 * math.sin(a), n), (200, 200, 200), 1)
        x0, y0, _ = s["start"]
        cv2.circle(img, to_px(x0, y0, n), 5, (255, 0, 255), -1)
        img = cv2.resize(img, (n * 2, n * 2), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(ROOT / f"plans/{wtag}_{sk}.png"), img)
        out[sk] = {"limits": lim, "collisions": coll[:20], "n_collisions": len(coll),
                   "victims_gt": [victim_gt(v) for v in s["victims"]]}
        print(sk, lim, "collisions:", len(coll), coll[:5])
    json.dump(out, open(ROOT / f"plans/{wtag}_plan.json", "w"), indent=1)


if __name__ == "__main__":
    main()
