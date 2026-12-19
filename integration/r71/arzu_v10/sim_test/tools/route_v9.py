#!/usr/bin/env python3
"""V9 test araci: R18 benzetimi icin gozlem noktasi secimi ve rota (YALNIZ simulasyon testi).

Gercek sistemde gozlem noktasini ve rotayi Sahra'nin R18'i (Nav2 + Supervisor) secer; bu modul canli testte kara
robotunu R18 gorevindeki hedef koordinatina (ALGILAMA ciktisi) goturebilmek icin onun sadelestirilmis bir benzetimidir.
Girdi: dunya yukseklik haritasi (sim_test/maps/<W>_height.npy, 0.1 m, -15..15 m; dunya geometrisi, kazazede GT'si
degil) ve hava taramasinin kazazede konumlari. R18 ile ayni olculer: gozlem mesafesi gorevden (2.175 m), LOOK-AT
noktasi ayni isinda 2.7-3.4 m (burada 3.0 m), rota uzerinde kazazedelere 1.8 m mesafe.
"""
import heapq
import math

import numpy as np

RES, LIM = 0.1, 15.0
OCC_H = 0.06            # layout_v7.find_corridors ile ayni (robotun gecemeyecegi yukseklik)
LOS_H = 0.35            # Esra registration: engel yuksekligi > 0.35 m gorus engeli
ROBOT_R = 0.5
STANDOFF = 1.8          # R18: rota uzerinde kazazedeye en az 1.8 m
STAGING = 3.0


class Grid:
    def __init__(self, hmap):
        self.h = np.nan_to_num(np.asarray(hmap, float), nan=0.0)
        self.n = self.h.shape[0]
        occ = self.h > OCC_H
        k = int(math.ceil(ROBOT_R / RES))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        disk = (np.hypot(xx, yy) * RES) <= ROBOT_R
        infl = np.zeros_like(occ)
        for dy, dx in zip(*np.nonzero(disk)):
            dy, dx = dy - k, dx - k
            infl |= np.roll(np.roll(occ, dy, 0), dx, 1)
        infl[:k, :] = infl[-k:, :] = True
        infl[:, :k] = infl[:, -k:] = True
        self.blocked = infl
        self.keep = np.zeros_like(infl)

    def ij(self, x, y):
        return int((y + LIM) / RES), int((x + LIM) / RES)

    def xy(self, i, j):
        return (j + 0.5) * RES - LIM, (i + 0.5) * RES - LIM

    def set_keepout(self, centers, r=STANDOFF):
        self.keep[:] = False
        I, J = np.mgrid[0:self.n, 0:self.n]
        X, Y = (J + 0.5) * RES - LIM, (I + 0.5) * RES - LIM
        for cx, cy in centers:
            self.keep |= np.hypot(X - cx, Y - cy) < r

    def free(self, x, y):
        i, j = self.ij(x, y)
        return 0 <= i < self.n and 0 <= j < self.n and not self.blocked[i, j] and not self.keep[i, j]

    def seg_free(self, a, b, step=0.05):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        for t in np.linspace(0, 1, max(2, int(d / step) + 1)):
            if not self.free(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])):
                return False
        return True

    def los(self, a, target, skip_end_m=1.0, step=0.05):
        """Kamera -> hedef gorusu: arada LOS_H'den yuksek engel yok (hedefin son skip_end_m'si haric)."""
        d = math.hypot(target[0] - a[0], target[1] - a[1])
        for t in np.linspace(0, 1, max(2, int(d / step) + 1)):
            if t * d > d - skip_end_m:
                break
            i, j = self.ij(a[0] + t * (target[0] - a[0]), a[1] + t * (target[1] - a[1]))
            if not (0 <= i < self.n and 0 <= j < self.n) or self.h[i, j] > LOS_H:
                return False
        return True

    def plan(self, a, b):
        """8 komsulu Dijkstra; (yol uzunlugu m, sadelestirilmis ara noktalar) ya da (inf, None)."""
        si, sj = self.ij(*a)
        gi, gj = self.ij(*b)
        if not self.free(*b):
            return math.inf, None
        blk = self.blocked | self.keep
        start_blocked = blk[si, sj]
        dist = {(si, sj): 0.0}
        prev = {}
        pq = [(0.0, si, sj)]
        nb = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142),
              (1, 1, 1.4142)]
        while pq:
            d, i, j = heapq.heappop(pq)
            if (i, j) == (gi, gj):
                break
            if d > dist.get((i, j), math.inf):
                continue
            for di, dj, c in nb:
                ni, nj = i + di, j + dj
                if not (0 <= ni < self.n and 0 <= nj < self.n):
                    continue
                if blk[ni, nj] and not (start_blocked and math.hypot(ni - si, nj - sj) * RES < 1.0):
                    continue
                nd = d + c * RES
                if nd < dist.get((ni, nj), math.inf):
                    dist[(ni, nj)] = nd
                    prev[(ni, nj)] = (i, j)
                    heapq.heappush(pq, (nd, ni, nj))
        if (gi, gj) not in dist:
            return math.inf, None
        cells = [(gi, gj)]
        while cells[-1] != (si, sj):
            cells.append(prev[cells[-1]])
        pts = [self.xy(i, j) for i, j in reversed(cells)]
        pts[0], pts[-1] = tuple(a), tuple(b)
        # sadelestirme: gorus hatti serbestse ara noktalari atla
        out = [pts[0]]
        k = 0
        while k < len(pts) - 1:
            m = len(pts) - 1
            while m > k + 1 and not self.seg_free(pts[k], pts[m]):
                m -= 1
            out.append(pts[m])
            k = m
        return dist[(gi, gj)], out


def choose_viewpoint(grid, robot_xy, target_xy, other_targets, obs_range=2.175, staging=STAGING, ang_step=15,
                     avoid_ray_deg=None, min_sep_deg=90):
    """R18 benzeri: hedef cevresinde isinlar; gozlem ve LOOK-AT noktasi serbest, gorus acik, rota var; en kisa rota."""
    grid.set_keepout([p for p in other_targets] + [target_xy])
    best = None
    for ang in range(0, 360, ang_step):
        if avoid_ray_deg is not None and abs((ang - avoid_ray_deg + 180) % 360 - 180) < min_sep_deg:
            continue                                                    # V9.1: ikinci bakis farkli yonden
        u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))        # robot -> hedef yonu
        obs = (target_xy[0] - obs_range * u[0], target_xy[1] - obs_range * u[1])
        stg = (target_xy[0] - staging * u[0], target_xy[1] - staging * u[1])
        if not (grid.free(*obs) and grid.free(*stg) and grid.seg_free(stg, obs)):
            continue
        if not (grid.los(obs, target_xy) and grid.los(stg, target_xy)):
            continue
        L, wps = grid.plan(robot_xy, stg)
        if wps is None:
            continue
        if best is None or L < best[0]:
            best = (L, ang, obs, stg, wps)
    if best is None:
        return None
    L, ang, obs, stg, wps = best
    return {"route_m": round(L, 2), "ray_deg": ang, "observe_xy": [round(obs[0], 3), round(obs[1], 3)],
            "staging_xy": [round(stg[0], 3), round(stg[1], 3)], "waypoints": [[round(x, 3), round(y, 3)] for x, y in wps]}
