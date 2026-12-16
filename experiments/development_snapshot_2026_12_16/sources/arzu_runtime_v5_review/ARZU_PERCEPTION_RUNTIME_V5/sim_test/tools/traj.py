"""Diferansiyel surus rotasi ureteci (robotun hareket kabiliyetine uygun) ve odometri benzetimi.

Sinirlar Esra'nin Nav2 ayarlarindan (RESCUE-UGV config/nav2_v5.yaml velocity_smoother):
  max v 0.5 m/s (rotalarda 0.4 kullanilir), max w 0.5 rad/s, dogrusal ivme 0.6 / yavaslama 0.8 m/s^2,
  acisal ivme 0.8 rad/s^2 (yavaslama 1.0). Robot yerinde donebilir (diferansiyel surus).
Rota komutlari:  ("goto", x, y) | ("face", x, y) | ("turn", derece) | ("arc", yaricap_m, derece) | ("wait", s)
Cikti: 0.01 s izgarada (t, x, y, yaw) sasi pozu.
"""
import math

import numpy as np

V_MAX, W_MAX = 0.4, 0.5
A_LIN, D_LIN = 0.6, 0.8
A_ANG, D_ANG = 0.8, 1.0
DT = 0.01


def _profile(dist, vmax, acc, dec):
    """Trapez hiz profili: mesafe -> zaman ornekli kumulatif konum (0.01 s)."""
    dist = abs(dist)
    if dist < 1e-9:
        return np.zeros(1)
    t_a, t_d = vmax / acc, vmax / dec
    d_ad = 0.5 * vmax * t_a + 0.5 * vmax * t_d
    if d_ad > dist:                       # ucgen profil
        vp = math.sqrt(2 * dist * acc * dec / (acc + dec))
        t_a, t_d, t_c = vp / acc, vp / dec, 0.0
    else:
        vp, t_c = vmax, (dist - d_ad) / vmax
    T = t_a + t_c + t_d
    ts = np.arange(0, T + DT, DT)
    s = np.empty_like(ts)
    for i, t in enumerate(ts):
        if t <= t_a:
            s[i] = 0.5 * acc * t * t
        elif t <= t_a + t_c:
            s[i] = 0.5 * acc * t_a * t_a + vp * (t - t_a)
        else:
            u = min(t - t_a - t_c, t_d)
            s[i] = 0.5 * acc * t_a * t_a + vp * t_c + vp * u - 0.5 * dec * u * u
    s[-1] = dist
    return s


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def generate(start, cmds):
    x, y, th = start
    out = [(x, y, th)]

    def rot(dth):
        nonlocal th
        s = _profile(dth, W_MAX, A_ANG, D_ANG)
        sg = 1.0 if dth >= 0 else -1.0
        th0 = th
        for v in s[1:]:
            out.append((x, y, th0 + sg * v))
        th = th0 + dth

    def lin(dist):
        nonlocal x, y
        s = _profile(dist, V_MAX, A_LIN, D_LIN)
        x0, y0 = x, y
        for v in s[1:]:
            out.append((x0 + v * math.cos(th), y0 + v * math.sin(th), th))
        x, y = x0 + dist * math.cos(th), y0 + dist * math.sin(th)

    for c in cmds:
        k = c[0]
        if k == "goto":
            dx, dy = c[1] - x, c[2] - y
            rot(_wrap(math.atan2(dy, dx) - th))
            lin(math.hypot(dx, dy))
        elif k == "face":
            rot(_wrap(math.atan2(c[2] - y, c[1] - x) - th))
        elif k == "turn":
            rot(math.radians(c[1]))
        elif k == "arc":                   # sabit egrilik: v = w * r (her ikisi de sinirlar icinde)
            r, ang = c[1], math.radians(c[2])
            w = min(W_MAX, V_MAX / abs(r)) * (1 if ang >= 0 else -1)
            s = _profile(abs(ang), abs(w), min(A_ANG, A_LIN / abs(r)), min(D_ANG, D_LIN / abs(r)))
            x0, y0, th0 = x, y, th
            cxr, cyr = x0 - r * math.sin(th0) * np.sign(ang), y0 + r * math.cos(th0) * np.sign(ang)
            for v in s[1:]:
                a = th0 + np.sign(ang) * v
                out.append((cxr + r * math.sin(a) * np.sign(ang), cyr - r * math.cos(a) * np.sign(ang), a))
            x, y, th = out[-1]
        elif k == "wait":
            for _ in range(int(round(c[1] / DT))):
                out.append((x, y, th))
        else:
            raise ValueError(k)
    a = np.array(out)
    t = np.arange(len(a)) * DT
    return np.column_stack([t, a])


def check_limits(tr):
    """Uretilen rotanin hiz/ivme sinirlarini sayisal olarak denetler (0.05 s pencere)."""
    t, x, y, th = tr.T
    k = 5
    v = np.hypot(np.diff(x[::k]), np.diff(y[::k])) / (DT * k)
    w = np.abs(np.diff(np.unwrap(th[::k]))) / (DT * k)
    acc = np.abs(np.diff(v)) / (DT * k)
    aacc = np.abs(np.diff(w)) / (DT * k)
    return {"v_max": float(v.max()), "w_max": float(w.max()), "lin_acc_max": float(acc.max()),
            "ang_acc_max": float(aacc.max()), "duration_s": float(t[-1]),
            "ok": bool(v.max() <= 0.5 + 1e-6 and w.max() <= 0.5 + 1e-6 and acc.max() <= 0.8 + 0.05
                       and aacc.max() <= 1.0 + 0.05)}


def pose_at(tr, t):
    i = np.searchsorted(tr[:, 0], t)
    i = min(max(i, 1), len(tr) - 1)
    t0, t1 = tr[i - 1, 0], tr[i, 0]
    a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    x = tr[i - 1, 1] + a * (tr[i, 1] - tr[i - 1, 1])
    y = tr[i - 1, 2] + a * (tr[i, 2] - tr[i - 1, 2])
    th = tr[i - 1, 3] + a * _wrap(tr[i, 3] - tr[i - 1, 3])
    return x, y, th


def simulate_odometry(tr, rate_hz=20.0, offset_s=0.013, seed=0):
    """Tekerlek odometrisi benzetimi: gercek artimlara olcek hatasi (run basina sabit) + gurultu.
    odom cercevesi = robotun baslangic pozu (diff-drive odometrisi gibi sifirdan baslar).
    Donus: [(t, x, y, yaw)] odom cercevesinde."""
    rng = np.random.default_rng(seed)
    ks, kth = rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03)
    sig_s, sig_th = 0.01, 0.01
    ts = np.arange(offset_s, tr[-1, 0], 1.0 / rate_hz)
    gt = [pose_at(tr, t) for t in ts]
    x0, y0, th0 = gt[0]
    ox, oy, oth = 0.0, 0.0, 0.0
    out = [(ts[0], ox, oy, oth)]
    for i in range(1, len(ts)):
        (xa, ya, ta), (xb, yb, tb) = gt[i - 1], gt[i]
        # artimlar robot cercevesinde
        dxw, dyw = xb - xa, yb - ya
        ds = dxw * math.cos(ta) + dyw * math.sin(ta)
        dth = _wrap(tb - ta)
        ds_n = ds * (1 + ks) + rng.normal(0, sig_s * math.sqrt(abs(ds) + 1e-12))
        dth_n = dth * (1 + kth) + rng.normal(0, sig_th * math.sqrt(abs(dth) + abs(ds) + 1e-12))
        ox += ds_n * math.cos(oth + dth_n / 2)
        oy += ds_n * math.sin(oth + dth_n / 2)
        oth = _wrap(oth + dth_n)
        out.append((ts[i], ox, oy, oth))
    return out, {"scale_error": float(ks), "yaw_scale_error": float(kth), "sigma_s": sig_s, "sigma_th": sig_th,
                 "rate_hz": rate_hz, "offset_s": offset_s, "seed": seed}
