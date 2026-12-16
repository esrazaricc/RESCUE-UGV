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
        ob.geom = {"extent_max_m": ext, "top_height_above_ground_m": top,
                   "plausible": bool(ext <= oc["max_human_extent_m"] and top <= oc["max_human_top_height_m"])}
        ob.nearest_h_m = float(hd[k])
        r_near = float(np.linalg.norm(P[k]))
        ob.nearest_sigma_m = oc["depth_sigma_base_m"] + oc["depth_sigma_quadratic_per_m"] * r_near * r_near
        return True

    def finish(self, ob):
        """Merkez kovaryansi = yuzey kovaryansi + merkez modeli sigmasi (kismi gorunumde daha buyuk)."""
        oc = self.cfg["observation"]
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
