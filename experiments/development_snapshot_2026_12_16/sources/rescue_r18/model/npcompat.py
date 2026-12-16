"""SciPy kurulu olmayan ortamlar (or. Gemstone karti) icin yalnizca NumPy ile yazilmis esdeger islemler.

perception_runtime yalnizca su dort SciPy islevini kullanir; burada ayni sonucu veren karsiliklari vardir:
    scipy.ndimage.label(mask, structure=np.ones((3, 3)))   -> label8
    scipy.ndimage.find_objects(labels)                     -> find_objects
    scipy.ndimage.binary_dilation(mask, structure=s)       -> binary_dilation   (s simetrik, tek boyutlu kenar)
    scipy.optimize.linear_sum_assignment(cost)             -> linear_sum_assignment (Hungarian / Kuhn-Munkres)
Esdegerlik testleri: tests/test_v2.py (SciPy ile birebir karsilastirma) ve tools/gemstone_check.py.
"""
from collections import deque

import numpy as np

_NEIGHBORS8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def label8(mask):
    """8-bagli bilesen etiketleme. Etiketler, bilesenin satir-oncelikli ilk pikseline gore 1..n (SciPy ile ayni sira)."""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    n = 0
    ys, xs = np.nonzero(mask)                     # satir-oncelikli sira
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        q = deque([(y0, x0)])
        while q:
            y, x = q.popleft()
            for dy, dx in _NEIGHBORS8:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    q.append((yy, xx))
    return lab, n


def find_objects(lab, n=None):
    """Her etiket icin (satir dilimi, sutun dilimi); SciPy gibi etiket sirasiyla."""
    n = int(lab.max()) if n is None else n
    if n == 0:
        return []
    ys, xs = np.nonzero(lab)
    ls = lab[ys, xs] - 1
    big = np.iinfo(np.int64).max
    y0 = np.full(n, big, np.int64)
    x0 = np.full(n, big, np.int64)
    y1 = np.full(n, -1, np.int64)
    x1 = np.full(n, -1, np.int64)
    np.minimum.at(y0, ls, ys)
    np.minimum.at(x0, ls, xs)
    np.maximum.at(y1, ls, ys)
    np.maximum.at(x1, ls, xs)
    return [(slice(int(a), int(b) + 1), slice(int(c), int(d) + 1)) for a, b, c, d in zip(y0, y1, x0, x1)]


def binary_dilation(mask, structure):
    """Ikili genisletme; goruntu disi 0 kabul edilir (SciPy border_value=0). structure tek boyutlu ve merkez simetrik olmali."""
    mask = np.asarray(mask, bool)
    s = np.asarray(structure, bool)
    kh, kw = s.shape
    if kh % 2 == 0 or kw % 2 == 0 or not np.array_equal(s, s[::-1, ::-1]):
        raise ValueError("structure must be odd-sized and point-symmetric")
    ry, rx = kh // 2, kw // 2
    h, w = mask.shape
    pad = np.zeros((h + 2 * ry, w + 2 * rx), bool)
    pad[ry:ry + h, rx:rx + w] = mask
    out = np.zeros((h, w), bool)
    for dy, dx in zip(*np.nonzero(s)):
        out |= pad[dy:dy + h, dx:dx + w]
    return out


def linear_sum_assignment(cost):
    """Dikdortgen maliyet matrisinde toplam maliyeti en kucuk birebir atama (Kuhn-Munkres, potansiyelli O(n^2 m)).
    Donus: (satir_indeksleri, sutun_indeksleri), satira gore sirali; SciPy ile ayni bicim."""
    c = np.asarray(cost, float)
    if c.ndim != 2:
        raise ValueError("cost must be 2-D")
    if not np.isfinite(c).all():
        raise ValueError("cost contains non-finite values")
    transposed = c.shape[0] > c.shape[1]
    if transposed:
        c = c.T
    n, m = c.shape
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)          # p[j]: sutun j'ye atanan satir (1 tabanli), 0 = bos
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = inf, 0
            row = c[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = sorted((p[j] - 1, j - 1) for j in range(1, m + 1) if p[j])
    r = np.array([a for a, _ in pairs], np.int64)
    k = np.array([b for _, b in pairs], np.int64)
    if transposed:
        order = np.argsort(k, kind="stable")
        r, k = k[order], r[order]
    return r, k
