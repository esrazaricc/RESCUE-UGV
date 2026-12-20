#!/usr/bin/env python3
"""Rota planlamak icin dunyanin ustten yukseklik haritasi (rig asagi bakarak, derinlikten).

  python topdown.py --world rescue_disaster_world_v5 --tag W1
Cikti: maps/<tag>_height.npy (0.1 m hucre, -15..15 m), maps/<tag>_height.png, maps/<tag>_rgb.png (ustten mozaik).
Yalnizca rota planlama/carpisma denetimi icindir; algilama veya takip girdisi DEGILDIR.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geom3  # noqa: E402
from rig3 import Rig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, LIM = 0.1, 15.0
N = int(2 * LIM / RES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--z", type=float, default=12.0)
    a = ap.parse_args()
    rig = Rig(a.world, ROOT / "logs")
    hmap = np.full((N, N), np.nan, np.float32)
    rgbmap = np.zeros((N, N, 3), np.uint8)
    vv, uu = np.mgrid[0:geom3.H, 0:geom3.W]
    for gx in np.arange(-12, 12.1, 6.0):
        for gy in np.arange(-12, 12.1, 6.0):
            f = None
            for _ in range(3):
                f = rig.grab(gx, gy, a.z, 0.0, math.pi / 2, 0.0, settle_s=0.3)
                if f is not None:
                    break
            if f is None:
                print("FAIL", gx, gy, rig.reject_reason)
                continue
            d = f["depth"].astype(np.float64)
            ok = np.isfinite(d) & (d > 0.1) & (d < 29.9)
            p = geom3.cam_to_world(geom3.backproject(uu[ok], vv[ok], d[ok]), (gx, gy, a.z), (0, math.pi / 2, 0))
            ix = ((p[:, 0] + LIM) / RES).astype(int)
            iy = ((p[:, 1] + LIM) / RES).astype(int)
            m = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < N)
            ix, iy, z = ix[m], iy[m], p[m, 2]
            cur = hmap[iy, ix]
            upd = ~np.isfinite(cur) | (z > cur)
            hmap[iy[upd], ix[upd]] = z[upd]
            rgbmap[iy, ix] = f["rgb"][ok][m]
            print("tile", gx, gy, int(m.sum()))
    rig.close()
    out = ROOT / "maps"
    out.mkdir(exist_ok=True)
    np.save(out / f"{a.tag}_height.npy", hmap)
    vis = np.nan_to_num(hmap, nan=-1.0)
    img = np.clip((vis + 0.2) / 3.0 * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
    img[~np.isfinite(hmap)] = 0
    img = cv2.flip(img, 0)                 # goruntude yukari = +y
    rgbv = cv2.flip(cv2.cvtColor(rgbmap, cv2.COLOR_RGB2BGR), 0)
    for k in range(-15, 16, 5):            # 5 m izgara
        c = int((k + LIM) / RES)
        for im in (img, rgbv):
            cv2.line(im, (c, 0), (c, N - 1), (255, 255, 255), 1)
            cv2.line(im, (0, N - 1 - c), (N - 1, N - 1 - c), (255, 255, 255), 1)
    cv2.imwrite(str(out / f"{a.tag}_height.png"), img)
    cv2.imwrite(str(out / f"{a.tag}_rgb.png"), rgbv)
    json.dump({"res_m": RES, "lim_m": LIM, "z_cam": a.z, "note": "grid 5 m; image up = +y, right = +x"},
              open(out / f"{a.tag}_map.json", "w"))


if __name__ == "__main__":
    main()
