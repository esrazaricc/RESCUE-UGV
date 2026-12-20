"""Kazazede konumu, mesafesi ve belirsizligi.

  * PoseBuffer: odometri (rescue_ugv/odom -> rescue_ugv/chassis) sensor zaman damgasinda enterpolasyonla bulunur.
    Gazebo gercek pozu bu modulun girdisi DEGILDIR.
  * VictimLocalizer: kamera modeli (ic + dis parametreler tracking_config.json'dan), sicak/derinlik piksellerinden
    olculen yuzey noktasi ve tahmini kazazede merkezi, kovaryans; konum bloklari uc cercevede verilir:
      - odom   (rescue_ugv/odom)                          : takipte birlestirilen tahmin
      - base   (rescue_ugv/chassis, robot merkezi)        : robot merkezine gore konum + mesafe
      - camera (rescue_ugv/chassis/front_camera_optical)  : anlik kamera cercevesi
Hesaplama V3 target_tracker.py ile aynidir; robot merkezi (base) bloklari ve mesafeleri V4'te eklendi.
"""
import math

import numpy as np

from perception_runtime import _num

_R_LO = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # optik -> kamera link
CHI2_95_2D = 2.4477                                                          # sqrt(chi2_2(0.95))


# ---------------------------------------------------------------- donusum yardimcilari
def quat_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("invalid quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


class PoseBuffer:
    """Odometri pozlari (odom_frame -> base_frame). lookup(stamp) sensor zaman damgasindaki pozu dondurur:
    iki komsu odometri arasinda dogrusal + kuaterniyon slerp enterpolasyonu. Aralik disinda yalnizca
    max_extrapolation_s icinde en yakin poz kullanilir; aksi halde None + neden."""

    def __init__(self, odom_frame, base_frame, max_gap_s, max_extrapolation_s, horizon_s):
        self.odom_frame, self.base_frame = odom_frame, base_frame
        self.max_gap_ns = int(max_gap_s * 1e9)
        self.max_extra_ns = int(max_extrapolation_s * 1e9)
        self.horizon_ns = int(horizon_s * 1e9)
        self.t, self.p, self.q = [], [], []
        self.rejected = 0

    def add(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        if frame_id != self.odom_frame or child_frame_id != self.base_frame:
            self.rejected += 1
            return False, "unexpected_frames"
        vals = list(xyz) + list(quat_xyzw)
        if not all(math.isfinite(float(v)) for v in vals) or sum(float(v) ** 2 for v in quat_xyzw) < 0.5:
            self.rejected += 1
            return False, "invalid_pose"
        stamp_ns = int(stamp_ns)
        if self.t and stamp_ns <= self.t[-1]:
            self.rejected += 1
            return False, "non_monotonic_stamp"
        self.t.append(stamp_ns)
        self.p.append(np.asarray(xyz, float))
        self.q.append(np.asarray(quat_xyzw, float))
        while self.t and self.t[-1] - self.t[0] > self.horizon_ns:
            self.t.pop(0), self.p.pop(0), self.q.pop(0)
        return True, None

    def lookup(self, stamp_ns):
        if not self.t:
            return None, "no_odometry"
        s = int(stamp_ns)
        if s < self.t[0]:
            if self.t[0] - s <= self.max_extra_ns:
                return make_T(quat_to_matrix(self.q[0]), self.p[0]), "nearest_before_buffer"
            return None, "stamp_before_odometry_buffer"
        if s > self.t[-1]:
            if s - self.t[-1] <= self.max_extra_ns:
                return make_T(quat_to_matrix(self.q[-1]), self.p[-1]), "nearest_latest"
            return None, "stamp_after_latest_odometry"
        i = int(np.searchsorted(self.t, s, side="right")) - 1
        if self.t[i] == s:
            return make_T(quat_to_matrix(self.q[i]), self.p[i]), "exact"
        t0, t1 = self.t[i], self.t[i + 1]
        if t1 - t0 > self.max_gap_ns:
            return None, "odometry_gap_too_large"
        a = (s - t0) / (t1 - t0)
        p = (1 - a) * self.p[i] + a * self.p[i + 1]
        return make_T(quat_to_matrix(_slerp(self.q[i], self.q[i + 1], a)), p), "interpolated"


def _ray_cov(p, sig_lat, sig_rad):
    r = p / max(np.linalg.norm(p), 1e-9)
    a = np.array([1.0, 0.0, 0.0]) if abs(r[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(r, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(r, e1)
    B = np.stack([e1, e2, r], axis=1)
    return B @ np.diag([sig_lat ** 2, sig_lat ** 2, sig_rad ** 2]) @ B.T


def cov_out(C):
    return [[_num(C[i, j], 5) for j in range(3)] for i in range(3)]


def pos_block(frame, stamp, p, C, sources, measured):
    return {"frame_id": frame, "stamp_ns": int(stamp), "xyz_m": [_num(v, 3) for v in p],
            "covariance_m2": cov_out(C), "sigma_xyz_m": [_num(math.sqrt(max(C[i, i], 0.0)), 3) for i in range(3)],
            "horizontal_95_radius_m": _num(CHI2_95_2D * math.sqrt(max(np.linalg.eigvalsh(C[:2, :2]).max(), 0.0)), 3),
            "sources": sources, "measured_this_frame": measured}


def map_block(frame, stamp, T_map_odom, p_odom, C_odom, sig_xy, sig_yaw, lookup):
    """V5: odom noktasini map'e tasir. Kovaryans: R C R^T + TF konum belirsizligi (xy) + yaw belirsizliginin
    noktaya etkisi (odom orijinine uzaklikla orantili, yaw'a dik yonde)."""
    R, t = T_map_odom[:3, :3], T_map_odom[:3, 3]
    q = R @ np.asarray(p_odom, float)
    p = q + t
    C = R @ C_odom @ R.T
    C[:2, :2] += np.eye(2) * sig_xy ** 2
    j = np.array([-q[1], q[0], 0.0])
    C += np.outer(j, j) * sig_yaw ** 2
    b = pos_block(frame, stamp, p, C, ["fused_track_estimate", "odometry", "map_tf"], True)
    b["tf_lookup"] = lookup
    b["tf_sigma_xy_m"], b["tf_sigma_yaw_rad"] = _num(sig_xy, 4), _num(sig_yaw, 5)
    return b


def axial_interval(v0, v1, lo, hi, L, sL, tol):
    """V6.3: govde ekseni uzerinde merkez araligi. Govde [c-L/2, c+L/2] gorunen araligi [v0, v1] kapsamali ve bos alan
    sinirlarini (lo, hi; None = bilgi yok) asmamali. Donus: (merkez, sigma) = uygun araligin ortasi,
    duzgun dagilim sigmasi + boy onbilgisi (sL/2). Sinirlar tol'den fazla celisirse None (tutarsiz)."""
    cmin = v1 - L / 2.0 if lo is None else max(v1 - L / 2.0, lo + L / 2.0)
    cmax = v0 + L / 2.0 if hi is None else min(v0 + L / 2.0, hi - L / 2.0)
    if cmin > cmax + tol:
        return None
    if cmin > cmax:
        cmin = cmax = (cmin + cmax) / 2.0
    return (cmin + cmax) / 2.0, (cmax - cmin) / (2.0 * np.sqrt(3.0)) + sL / 2.0


class VictimLocalizer:
    def __init__(self, cfg):
        self.cfg = cfg
        fr, cam = cfg["frames"], cfg["camera"]
        self.H, self.W = cam["image_hw"]
        self.fx, self.fy, self.cx, self.cy = cam["intrinsics_fx_fy_cx_cy"]
        self.T_base_cam = make_T(rpy_to_matrix(*cam["base_from_camera_rpy_rad"]) @ _R_LO,
                                 np.asarray(cam["base_from_camera_xyz_m"], float))     # base <- optik
        pc = cfg["pose"]
        self.poses = PoseBuffer(fr["odom_frame_id"], fr["base_frame_id"], pc["max_interpolation_gap_s"],
                                pc["max_extrapolation_s"], pc["buffer_horizon_s"])

    # ----- kamera modeli
    def backproject(self, u, v, d):
        return np.stack([(u - self.cx) / self.fx * d, (v - self.cy) / self.fy * d, d], axis=-1)

    def project(self, p):
        if p[2] <= 1e-6:
            return None
        return self.fx * p[0] / p[2] + self.cx, self.fy * p[1] / p[2] + self.cy

    def height_above_ground(self, P):
        """Optik cercevedeki noktalarin zeminden yuksekligi (duz zemin varsayimi)."""
        return (P @ self.T_base_cam[:3, :3].T[:, 2] + self.T_base_cam[2, 3]
                + self.cfg["observation"]["base_height_above_ground_m"])

    # ----- tek kare olcum
    def measure(self, ys, xs, D, ob):
        """Piksel kumesinden yuzey noktasi + tahmini kazazede merkezi (optik cerceve) ve kovaryans."""
        oc = self.cfg["observation"]
        dlo, dhi = oc["depth_range_m"]
        d = D[ys, xs]
        v = np.isfinite(d) & (d > dlo) & (d < dhi)
        if int(v.sum()) < oc["min_depth_pixels"]:
            return False
        ys, xs, d = ys[v], xs[v], d[v]
        ys_all, xs_all, d_all = ys, xs, d
        dm = float(np.median(d))
        keep = np.abs(d - dm) <= oc["depth_inlier_band_m"]
        ys, xs, d = ys[keep], xs[keep], d[keep]
        if len(d) < oc["min_depth_pixels"]:
            return False
        P = self.backproject(xs.astype(float), ys.astype(float), d.astype(float))
        surf = P.mean(axis=0)
        rng = float(np.linalg.norm(surf))
        sig_r = oc["depth_sigma_base_m"] + oc["depth_sigma_quadratic_per_m"] * rng * rng
        sig_l = oc["pixel_sigma_px"] * rng / self.fx
        cov_s = _ray_cov(surf, sig_l, sig_r)
        ray = surf / max(rng, 1e-9)
        center = surf + ray * oc["center_offset_m"]
        ob.surface_c, ob.center_c, ob.cov_surface_c, ob.range_m = surf, center, cov_s, rng
        ob.extent_m = [float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1]))]
        ob.depth_ok = True
        # V4: robot merkezi (base) cercevesinde geometri: metrik boyut, zeminden ust yukseklik, en yakin yuzey
        Pb = P @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]
        hg = Pb[:, 2] + oc["base_height_above_ground_m"]
        hd = np.hypot(Pb[:, 0], Pb[:, 1])
        k = int(np.argmin(hd))
        ext = float(max(np.ptp(Pb[:, 0]), np.ptp(Pb[:, 1]), np.ptp(hg)))
        top = float(hg.max())
        area = float(np.sum((d / self.fx) * (d / self.fy)))        # kameraya donuk gorunen sicak yuzey alani
        ext_h = float(np.hypot(np.ptp(Pb[:, 0]), np.ptp(Pb[:, 1])))   # zemindeki izdusumun kosegeni
        ob.geom = {"extent_max_m": ext, "top_height_above_ground_m": top, "visible_area_m2": area,
                   "extent_horizontal_m": ext_h,
                   "plausible": bool(ext <= oc["max_human_extent_m"] and top <= oc["max_human_top_height_m"])}
        ob.nearest_h_m = float(hd[k])
        r_near = float(np.linalg.norm(P[k]))
        ob.nearest_sigma_m = oc["depth_sigma_base_m"] + oc["depth_sigma_quadratic_per_m"] * r_near * r_near
        ob.center_model = None
        bm = self.cfg.get("body_model")
        ob.bm_args = (xs_all, ys_all, d_all, D) if (bm and bm.get("enabled")) else None
        return True

    def free_bound(self, c0, e1, perp, start, side, bmid, D, L, fc):
        """V6.3 bos alan siniri (base cercevesi, duz zemin). Gorunen ucun otesinde govde ekseni boyunca adim adim,
        probe_heights_m yuksekliklerindeki noktalar kameraya izdusurulur ve olculen derinlikle karsilastirilir:
          olculen < beklenen - occluder_margin_m  -> nokta ortulu (govde orada olabilir, taramaya devam)
          olculen > beklenen + free_margin_m      -> isin noktanin otesine geciyor: nokta BOS (govde orada olamaz)
          aksi / derinlik yok                      -> yuzey ya da bilinmiyor (devam)
        Butun yukseklikler BOS olan ilk adimda govde ucu icin ust sinir dondurulur. Goruntu disina cikilirsa ya da
        govde boyu (+ scan_extra_m) icinde bos alan yoksa sinir yoktur (None): o tarafta bilgi yok."""
        R, t = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
        gz = self.cfg["observation"]["base_height_above_ground_m"]
        H, W = D.shape
        step = fc["step_m"]
        k = 1
        while k * step <= L + fc["scan_extra_m"]:
            x = start + side * k * step
            states = []
            for h in fc["probe_heights_m"]:
                P = np.array([c0[0] + e1[0] * x + perp[0] * bmid, c0[1] + e1[1] * x + perp[1] * bmid, h - gz])
                pc = R.T @ (P - t)
                uv = self.project(pc)
                if uv is None or not (0.0 <= uv[0] < W - 0.5 and 0.0 <= uv[1] < H - 0.5):
                    return None, "image_border"
                u, v = int(round(uv[0])), int(round(uv[1]))
                win = D[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2]
                fin = np.isfinite(win)
                if not fin.any():
                    states.append("unknown")
                    continue
                dm = float(np.median(win[fin]))
                if dm < pc[2] - fc["occluder_margin_m"]:
                    states.append("occluded")
                elif dm > pc[2] + fc["free_margin_m"]:
                    states.append("free")
                else:
                    states.append("surface")
            if all(s == "free" for s in states):
                return start + side * (k - 0.5) * step, ("free_adjacent" if k == 1 else "free_after_occluder")
            k += 1
        return None, "no_free_space_within_body_length"

    def body_center(self, ob, xs, ys, d, D, bm):
        """V6 govde merkezi kestirimi (robot merkezi / base cercevesinde, duz zemin).

        Gorunen sicak noktalar (genis derinlik bandi: en yakin %5'lik derinlikten itibaren L + pay) zemine izdusurulur:
          * durus: zeminden ust yukseklik >= upright_top_m -> oturan/dik; aksi halde yatan (ust > side_lying_top_m ise
            yan yatan, govde eni kucuk);
          * yatan: izdusum ana ekseni (PCA). Gorunen boy >= full_length_fraction * L -> merkez gorunen boyun ortasi.
            Kisa gorunum ve eksen bakis isinina yakin (bas/ayak tarafindan) -> merkez = yakin uc + L/2 (isin yonunde).
            Kisa gorunum ve eksen bakisa dik (ortulu yan gorunum) -> orta nokta, gorunmeyen boy belirsizlige girer.
            Eksene dik yonde: gorunen en, govde eninden darsa uzak tarafa W/2 kaydirilir.
          * oturan: merkez = gorunen yuzey + gorunmeyen derinligin yarisi (isin yonunde).
        Belirsizlik: L ve W onbilgi dagilimi (std) + gorunmeyen kisim (duzgun dagilim) + kalibre artik (sigma0).
        """
        P = self.backproject(xs.astype(float), ys.astype(float), d.astype(float))
        Pb = P @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]
        hg = Pb[:, 2] + self.cfg["observation"]["base_height_above_ground_m"]
        q05 = float(np.percentile(np.hypot(Pb[:, 0], Pb[:, 1]), 5))
        rr = np.hypot(Pb[:, 0], Pb[:, 1])
        m = rr <= q05 + bm["length_m"] + bm["depth_margin_m"]
        if int(m.sum()) < self.cfg["observation"]["min_depth_pixels"]:
            return
        Pb, hg, rr = Pb[m], hg[m], rr[m]
        xy = Pb[:, :2]
        c0 = xy.mean(axis=0)
        rhat = c0 / max(np.linalg.norm(c0), 1e-9)
        top = float(np.percentile(hg, 98))
        L, W = bm["length_m"], bm["width_m"]
        sL, sW = bm["length_sigma_m"], bm["width_sigma_m"]
        info = {"top_m": top}
        if top >= bm["upright_top_m"]:
            posture = "upright_or_sitting"
            depth_vis = float(np.ptp(xy @ rhat))
            hidden = max(0.0, bm["sitting_depth_m"] - depth_vis)
            cxy = c0 + rhat * (hidden / 2.0)
            # gizli derinlik onbilgiden bilinir (sapma onbilginin kendi dagilimi kadardir)
            Cxy = (np.outer(rhat, rhat) * (bm["sitting_depth_sigma_m"] / 2.0) ** 2
                   + np.eye(2) * (bm["sitting_depth_sigma_m"] / 2.0) ** 2)
            cz = top / 2.0
            info.update(depth_visible_m=depth_vis,
                        cross_width_m=float(np.ptp(xy @ np.array([-rhat[1], rhat[0]]))))   # V7: yalniz rapor
        else:
            posture = "lying_side" if top >= bm["side_lying_top_m"] else "lying"
            Wp = bm["side_lying_width_m"] if posture == "lying_side" else W
            X = xy - c0
            ev, evec = np.linalg.eigh(np.cov(X.T) if len(X) > 2 else np.eye(2))
            e1 = evec[:, int(np.argmax(ev))]
            a = X @ e1
            perp = np.array([-e1[1], e1[0]])
            b = X @ perp
            l_vis, w_vis = float(np.ptp(a)), float(np.ptp(b))
            if l_vis < w_vis:                      # eksen belirsiz (kisa ve genis gorunum): bakisa gore kur
                e1 = rhat.copy() if abs(rhat @ e1) < 0.5 else e1
                perp = np.array([-e1[1], e1[0]])
                a, b = X @ e1, X @ perp
                l_vis, w_vis = float(np.ptp(a)), float(np.ptp(b))
            cosr = abs(float(e1 @ rhat))
            sa = np.sign(float(e1 @ rhat)) or 1.0     # eksen uzerinde robottan uzaklasan yon
            rperp = np.array([-rhat[1], rhat[0]])
            l_cross = float(np.ptp(X @ rperp))         # bakis isinina dik gorunen genislik
            occluded = bool(getattr(ob, "occl", False) or getattr(ob, "edge", False))
            end_on = (cosr >= np.cos(np.radians(bm["end_on_max_angle_deg"]))
                      or (l_cross <= Wp + bm["end_on_width_margin_m"] and not occluded))
            if l_vis >= bm["full_length_fraction"] * L:
                ca, sig_a, mode = (a.min() + a.max()) / 2.0, sL / 2.0, "full_length"
            elif end_on:
                # govde ekseni bakis isini yonunde: gorunen yakin uc + L/2 (isin boyunca, robottan uzaga)
                e1, perp = rhat.copy(), rperp.copy()
                a, b = X @ e1, X @ perp
                sa = 1.0
                ca, sig_a, mode = a.min() + L / 2.0, np.hypot(sL / 2.0, bm["end_on_extra_sigma_m"]), "end_on"
                info.update(cross_width_m=l_cross)
            else:
                ca, sig_a, mode = (a.min() + a.max()) / 2.0, max(L - l_vis, 0.0) / (2 * np.sqrt(3)) + sL / 2.0, \
                    "partial_side"
            fs = bm.get("free_space") or {}
            if fs.get("enabled") and D is not None and mode in ("partial_side", "full_length"):
                # V6.3: gorunen uclarin otesinde bos alan siniri; kismi gorunumde merkez uygun aralik ortasina konur
                a0, a1 = float(np.percentile(a, 2)), float(np.percentile(a, 98))
                bmid = float((np.percentile(b, 2) + np.percentile(b, 98)) / 2.0)
                lo, lo_why = self.free_bound(c0, e1, perp, a0, -1.0, bmid, D, L, fs)
                hi, hi_why = self.free_bound(c0, e1, perp, a1, +1.0, bmid, D, L, fs)
                info["extent"] = {"c0": [float(c0[0]), float(c0[1])], "e1": [float(e1[0]), float(e1[1])],
                                  "a0": a0, "a1": a1, "lo": lo, "hi": hi, "lo_reason": lo_why, "hi_reason": hi_why}
                if mode == "partial_side" and (lo is not None or hi is not None):
                    sol = axial_interval(a0, a1, lo, hi, L, sL, fs["inconsistency_tolerance_m"])
                    if sol is not None:                 # takipci ize baglandiktan sonra uygular (V6.3)
                        info["extent"]["single_view"] = [float(sol[0]), float(sol[1])]
            sb = np.sign(float(perp @ rhat)) or 1.0
            if w_vis < Wp:
                nearb = b.min() if sb > 0 else b.max()
                cb, sig_b = nearb + sb * Wp / 2.0, sW / 2.0       # gorunmeyen yarim en onbilgiden (W std / 2)
            else:
                cb, sig_b = (b.min() + b.max()) / 2.0, sW / 2.0
            cxy = c0 + e1 * ca + perp * cb
            B = np.stack([e1, perp], axis=1)
            Cxy = B @ np.diag([sig_a ** 2, sig_b ** 2]) @ B.T
            cz = top / 2.0
            info.update(mode=mode, visible_length_m=l_vis, visible_width_m=w_vis, axis_to_ray_cos=cosr)
        s0 = bm["residual_sigma_m"]
        cb3 = np.array([cxy[0], cxy[1], cz - self.cfg["observation"]["base_height_above_ground_m"]])
        Cb = np.zeros((3, 3))
        Cb[:2, :2] = Cxy + np.eye(2) * s0 ** 2
        Cb[2, 2] = (top / 4.0) ** 2 + s0 ** 2
        R = self.T_base_cam[:3, :3]
        ob.center_c = R.T @ (cb3 - self.T_base_cam[:3, 3])
        ob.center_model_cov_c = R.T @ Cb @ R
        rh = cb3[:2] / max(np.linalg.norm(cb3[:2]), 1e-9)      # robot merkezinden merkeze yatay yon
        info["sigma_radial_m"] = float(np.sqrt(max(float(rh @ (Cxy + np.eye(2) * s0 ** 2) @ rh), 0.0)))
        info.update(posture=posture, center_base=[float(v) for v in cb3],
                    sigma_center_h_m=float(np.sqrt(max(np.linalg.eigvalsh(Cxy + np.eye(2) * s0 ** 2).max(), 0.0))))
        ob.center_model = info

    def finish(self, ob):
        """Merkez kovaryansi = yuzey kovaryansi + merkez modeli sigmasi (kismi gorunumde daha buyuk).
        V6 govde modeli etkinse: yuzey kovaryansi + govde modeli kovaryansi."""
        oc = self.cfg["observation"]
        bm = self.cfg.get("body_model")
        if getattr(ob, "bm_args", None) is not None and bm and bm.get("enabled"):
            self.body_center(ob, *ob.bm_args, bm)
            ob.bm_args = None
        if getattr(ob, "center_model", None) is not None and getattr(ob, "center_model_cov_c", None) is not None:
            ob.cov_center_c = ob.cov_surface_c + ob.center_model_cov_c
            return
        partial = ob.edge or ob.occl
        sc = oc["center_sigma_partial_m"] if partial else oc["center_sigma_full_m"]
        ob.cov_center_c = ob.cov_surface_c + np.eye(3) * sc * sc

    # ----- robot merkezi (base) cercevesi
    def base_from_odom(self, T_odom_cam, p_odom, C_odom):
        T_odom_base = T_odom_cam @ np.linalg.inv(self.T_base_cam)
        Ti = np.linalg.inv(T_odom_base)
        R = Ti[:3, :3]
        return R @ p_odom + Ti[:3, 3], R @ C_odom @ R.T

    def base_from_camera(self, p_cam, C_cam):
        R = self.T_base_cam[:3, :3]
        return R @ p_cam + self.T_base_cam[:3, 3], R @ C_cam @ R.T

    @staticmethod
    def robot_center_distances(p_base):
        """Robot merkezinden (base orijini) noktaya: 3B ve yatay (x-y) mesafe."""
        return float(np.linalg.norm(p_base)), float(math.hypot(p_base[0], p_base[1]))

    @staticmethod
    def horizontal_distance_sigma(p_base, C_base):
        """Yatay mesafenin 1-sigma belirsizligi: kovaryansin robot merkezinden hedefe dogru (radyal) yatay bileseni."""
        r = math.hypot(p_base[0], p_base[1])
        if r < 1e-9:
            return float(math.sqrt(max(np.linalg.eigvalsh(C_base[:2, :2]).max(), 0.0)))
        u = np.array([p_base[0] / r, p_base[1] / r])
        return float(math.sqrt(max(float(u @ C_base[:2, :2] @ u), 0.0)))
