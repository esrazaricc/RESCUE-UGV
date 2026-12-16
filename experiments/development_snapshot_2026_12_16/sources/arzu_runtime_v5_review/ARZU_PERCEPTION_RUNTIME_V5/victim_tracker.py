"""Kalici kazazede takibi (kara). V2 cikti yapisi korunur; "targets", "untracked_observations", "tracking" eklenir.

    from victim_tracker import TrackedGroundRuntime
    trt = TrackedGroundRuntime("tracking_config.json")            # V2 runtime'i (config.json) icinde yukler
    trt.add_odometry(stamp_ns, "rescue_ugv/odom", "rescue_ugv/chassis", (x, y, z), (qx, qy, qz, qw))
    out = trt.step(stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                   sensor_stamps_ns={"rgb": s, "thermal": s, "depth": s})

Ilkeler
  * V2 runtime (perception_runtime.py, config.json) ve ONNX model DEGISMEZ.
  * Poz: odometri, sensor zaman damgasinda enterpolasyon (victim_localizer.PoseBuffer). Gazebo gercek pozu girdi degildir.
  * Ilisklendirme: odom cercevesinde statik hedef Kalman filtresi, Mahalanobis kapisi + Hungarian atama.
    Ayni karede birden fazla kazazede ayri hedeflerdir (atama bire birdir).
  * Gecici kayip: hedef silinmez (LOST_TEMPORARY); yeniden gorulurse ayni ID ile devam eder. Sure dolunca EXPIRED;
    reid_memory_s icinde ayni yerde tekrar gorulurse ayni ID geri gelir.
  * Ayni sensor karesi (ayni zaman damgalari veya ayni icerik) yeni gozlem sayilmaz.
  * Hareket komutu uretilmez (motion_authorized her zaman false).
  * Tum parametreler tracking_config.json'dadir; test verisine gore ayarlanmamistir.
Hesaplama V3 target_tracker.py ile aynidir. V4'te eklenen: robot merkezi (base) cercevesinde konum, kovaryans ve
mesafeler (position.*.base, distance.robot_center_*), en yakin yuzey mesafesi, geometrik uygunluk kurali,
1,8-2 m yaklasma dogrulamasi ("approach", son 12 kare), dosyalara bolunmus yapi.
"""
import copy
import hashlib
import json
import math
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np

import perception_runtime as prt
from perception_runtime import PerceptionRuntime, _num
from multimodal_verifier import ApproachVerifier, MultimodalVerifier, size_status, vis_label
from victim_localizer import PoseBuffer, VictimLocalizer, cov_out, map_block, pos_block

TRACKING_SCHEMA = "rescue_target_tracking_v3"      # tracking_config.json semasi (degismedi)
OUTPUT_SCHEMA = "rescue_target_tracking_v3"        # cikti: V3 alanlari aynen + V4 ek alanlari (geriye uyumlu)
STATES = ("THERMAL_ONLY", "RGB_THERMAL", "MULTI_OBSERVATION_CONFIRMED", "LOST_TEMPORARY", "EXPIRED")


class GroundTargetTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.loc = VictimLocalizer(cfg)
        self.ver = MultimodalVerifier(cfg, self.loc)
        self.appr = ApproachVerifier(cfg)
        self.window = deque(maxlen=cfg["approach"]["window_frames"])     # son islenmis kareler (yaklasma)
        self.poses = self.loc.poses
        mc = cfg.get("map")
        self.map_tf = None if not mc else PoseBuffer(mc["map_frame_id"], cfg["frames"]["odom_frame_id"],
                                                     mc["max_interpolation_gap_s"], mc["max_extrapolation_s"],
                                                     mc["buffer_horizon_s"])
        self.H, self.W = self.loc.H, self.loc.W
        self.fx, self.fy, self.cx, self.cy = self.loc.fx, self.loc.fy, self.loc.cx, self.loc.cy
        self.T_base_cam = self.loc.T_base_cam
        self.tracks = OrderedDict()
        self.next_id = 1
        self.seen_frames = OrderedDict()
        self.last_stamp = None
        self.frames_processed = 0
        self.duplicate_frames = 0
        self.pose_mode = "odometry"

    # ----- takip
    def _new_track(self, z, R, now):
        tid = f"T{self.next_id:04d}"
        self.next_id += 1
        tr = {"id": tid, "x": z.copy(), "P": R.copy(), "first_ns": now, "last_ns": now, "last_upd_ns": now,
              "hist": [], "expired_ns": None, "expire_reason": None, "visible_misses": 0, "reacquired": 0,
              "last_obs": None, "max_conf": None}
        self.tracks[tid] = tr
        return tr

    @staticmethod
    def _kalman_update(tr, z, R):
        S = tr["P"] + R
        K = tr["P"] @ np.linalg.inv(S)
        tr["x"] = tr["x"] + K @ (z - tr["x"])
        tr["P"] = (np.eye(3) - K) @ tr["P"]
        tr["P"] = (tr["P"] + tr["P"].T) / 2

    def _record(self, tr, ob, now, cam_pos, surf_o, z):
        if tr["expired_ns"] is not None:
            tr["reacquired"] += 1
            tr["expired_ns"], tr["expire_reason"] = None, None
        elif now - tr["last_ns"] > int(self.cfg["lifecycle"]["lost_after_s"] * 1e9):
            tr["reacquired"] += 1
        tr["last_ns"], tr["last_upd_ns"], tr["visible_misses"] = now, now, 0
        tr["hist"].append({"ns": now, "rgb": ob.rgb, "thermal": ob.thermal, "conf": ob.rgb_conf,
                           "cam": None if cam_pos is None else cam_pos.copy(), "z": z.copy(),
                           "depth": ob.depth_ok})
        if len(tr["hist"]) > self.cfg["lifecycle"]["max_history"]:
            tr["hist"].pop(0)
        tr["last_obs"] = {"ob": ob, "surface_o": surf_o}
        oc = self.cfg["observation"]
        if ob.depth_ok:      # merkez modeli hatasi sistematiktir; tekrar gozlemle azalmaz -> raporda taban olarak eklenir
            tr["model_sigma"] = oc["center_sigma_partial_m"] if (ob.edge or ob.occl) else oc["center_sigma_full_m"]
        if ob.rgb_conf is not None:
            tr["max_conf"] = ob.rgb_conf if tr["max_conf"] is None else max(tr["max_conf"], ob.rgb_conf)
        if ob.size_check:                       # V5: tam gorunen gozlemde insan boyutu
            tr["size_verified"] = True
        if ob.size_check is not None and ob.geom is not None:
            tr["max_full_view_extent_m"] = max(tr.get("max_full_view_extent_m") or 0.0, ob.geom["extent_max_m"])
            tr["full_view_n"] = tr.get("full_view_n", 0) + 1

    def update(self, out, Tck, D, stamp_ns, T_odom_base, pose_info, content_hash=None):
        """out: V2 cikti sozlugu (kara). Tck: ham centikelvin (veya None), D: metre (gecersiz NaN) veya None.
        content_hash: ham sensor baytlarinin ozeti; ayni icerik farkli zaman damgasiyla gelse de yeni gozlem sayilmaz."""
        lc = self.cfg["lifecycle"]
        now = int(stamp_ns)
        key = (now, tuple(sorted((k, v) for k, v in out["sensor_stamps_ns"].items())))
        info = {"duplicate_frame": False, "duplicate_reason": None, "out_of_order_frame": False}
        dup = "same_sensor_stamps" if key in self.seen_frames else (
            "same_sensor_content" if content_hash is not None and content_hash in self.seen_frames else None)
        if dup or (self.last_stamp is not None and now < self.last_stamp):
            # islenmeyen kare: yeni gozlem yok, hedefler son halleriyle (bu karede gozlenmedi) raporlanir
            if dup:
                self.duplicate_frames += 1
                info["duplicate_frame"], info["duplicate_reason"] = True, dup
            else:
                info["out_of_order_frame"] = True
            for tr in self.tracks.values():
                tr["cur_obs"] = None
            T_oc = None if T_odom_base is None else T_odom_base @ self.T_base_cam
            return self._report(max(now, self.last_stamp or now), T_oc, [], info, pose_info)
        self.seen_frames[key] = True
        if content_hash is not None:
            self.seen_frames[content_hash] = True
        while len(self.seen_frames) > 4096:
            self.seen_frames.popitem(last=False)
        self.last_stamp = now
        self.frames_processed += 1
        obs = self.ver.observations(out, Tck, D)
        T_odom_cam = None if T_odom_base is None else T_odom_base @ self.T_base_cam
        untracked = []
        self.window.append({"ns": now, "T_odom_base": None if T_odom_base is None else T_odom_base.copy(),
                            "targets": {}})
        info["new_window_frame"] = True
        # V4 geometrik uygunluk: insana uymayan metrik boyut / yukseklik -> hedef olusturmaz, guncellemez
        keep = []
        for ob in obs:
            if ob.depth_ok and ob.geom is not None and not ob.geom["plausible"]:
                untracked.append((ob, "geometry_implausible_for_human"))
            else:
                keep.append(ob)
        obs = keep
        if T_odom_cam is None:
            for ob in obs:
                untracked.append((ob, "pose_unavailable"))
            untracked.sort(key=lambda u: u[1] != "pose_unavailable")
            self._age(now, None, D)
            return self._report(now, None, untracked, info, pose_info)
        Rw, tw = T_odom_cam[:3, :3], T_odom_cam[:3, 3]
        # surec gurultusu (odometri kaymasi)
        q = lc["process_noise_m_per_sqrt_s"] ** 2
        for tr in self.tracks.values():
            dt = max(0.0, (now - tr["last_upd_ns"]) / 1e9)
            tr["P"] = tr["P"] + np.eye(3) * q * dt
            tr["last_upd_ns"] = now
        ac = self.cfg["association"]
        meas = []
        for ob in obs:
            if ob.depth_ok:
                meas.append((ob, Rw @ ob.center_c + tw, Rw @ ob.cov_center_c @ Rw.T, Rw @ ob.surface_c + tw))
        tids = [t for t, tr in self.tracks.items()
                if tr["expired_ns"] is None or now - tr["expired_ns"] <= int(lc["reid_memory_s"] * 1e9)]
        assigned = {}
        if meas and tids:
            cost = np.full((len(meas), len(tids)), prt._BIG)
            ex = np.eye(3) * ac["association_extra_sigma_m"] ** 2
            for i, (ob, z, R, _) in enumerate(meas):
                for j, t in enumerate(tids):
                    tr = self.tracks[t]
                    dv = z - tr["x"]
                    if math.hypot(dv[0], dv[1]) > ac["max_distance_m"]:
                        continue
                    d2 = float(dv @ np.linalg.solve(tr["P"] + R + ex, dv))
                    if d2 <= ac["gate_chi2"]:
                        cost[i, j] = d2
            r, c = prt.linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < prt._BIG:
                    assigned[int(i)] = tids[int(j)]
        v5 = self.cfg.get("v5", {})
        ambiguous = set()
        ratio = v5.get("ambiguous_association_ratio")
        if ratio and assigned:
            # V5: gozlem, bu karede baska gozlemle eslesmeyen ikinci bir hedefin kapisinda ve maliyeti benzer ise
            # (birlesik kutu iki kazazedenin arasinda) hicbir hedefi guncellemez -> ID karismasi/suruklenme olmaz
            taken = set(assigned.values())
            for i, t in list(assigned.items()):
                j = tids.index(t)
                for k, t2 in enumerate(tids):
                    if t2 == t or t2 in taken or cost[i, k] >= prt._BIG:
                        continue
                    if cost[i, k] <= ratio * max(cost[i, j], 1e-6) + 1.0:
                        ambiguous.add(i)
                        break
        cam_pos = tw.copy()
        touched = set()
        for i, (ob, z, R, surf_o) in enumerate(meas):
            if i in ambiguous:
                untracked.append((ob, "ambiguous_between_close_targets"))
                continue
            if i in assigned:
                tr = self.tracks[assigned[i]]
                self._kalman_update(tr, z, R)
            elif ob.thermal and ob.edge_guard and not v5.get("edge_observation_can_create_target", True):
                untracked.append((ob, "edge_truncated_no_new_target"))
                continue
            elif ob.thermal:
                tr = self._new_track(z, R, now)
            else:
                untracked.append((ob, "rgb_only_no_thermal_support"))
                continue
            self._record(tr, ob, now, cam_pos, surf_o, z)
            tr["cur_obs"] = ob
            touched.add(tr["id"])
        # derinliksiz RGB/termal gozlemler: izdusumu kutu icine dusen izi gunceller (konum degismez)
        for ob in obs:
            if ob.depth_ok:
                continue
            best, bd = None, None
            for t, tr in self.tracks.items():
                if tr["expired_ns"] is not None or t in touched:
                    continue
                pc = np.linalg.solve(T_odom_cam, np.append(tr["x"], 1.0))[:3]
                uv = self.loc.project(pc)
                if uv is None:
                    continue
                x0, y0, x1, y1 = ob.bbox
                g = ac["bearing_gate_px"]
                if x0 - g <= uv[0] <= x1 + g and y0 - g <= uv[1] <= y1 + g:
                    dist = math.hypot(uv[0] - (x0 + x1) / 2, uv[1] - (y0 + y1) / 2)
                    if bd is None or dist < bd:
                        best, bd = tr, dist
            if best is None:
                untracked.append((ob, "no_depth_no_matching_target"))
                continue
            self._record(best, ob, now, cam_pos, None, best["x"].copy())
            best["cur_obs"] = ob
            touched.add(best["id"])
        self._age(now, T_odom_cam, D, touched)
        return self._report(now, T_odom_cam, untracked, info, pose_info, touched)

    def _age(self, now, T_odom_cam, D, touched=()):
        lc = self.cfg["lifecycle"]
        for t, tr in self.tracks.items():
            if t not in touched:
                tr["cur_obs"] = None
            if tr["expired_ns"] is not None or t in touched:
                continue
            tr["in_view"] = None
            if T_odom_cam is not None:
                pc = np.linalg.solve(T_odom_cam, np.append(tr["x"], 1.0))[:3]
                uv = self.loc.project(pc)
                inv = bool(uv is not None and 0 <= uv[0] < self.W and 0 <= uv[1] < self.H)
                tr["in_view"] = inv
                if inv and pc[2] <= lc["visible_miss_max_range_m"] and D is not None:
                    u, v = int(uv[0]), int(uv[1])
                    dz = D[v, u]
                    unocc = (not np.isfinite(dz)) or dz >= pc[2] - lc["visible_miss_occlusion_margin_m"]
                    if unocc:
                        tr["visible_misses"] += 1
            if now - tr["last_ns"] > int(lc["ttl_s"] * 1e9):
                tr["expired_ns"], tr["expire_reason"] = now, "ttl_exceeded"
            elif tr["visible_misses"] >= lc["max_visible_misses"]:
                tr["expired_ns"], tr["expire_reason"] = now, "not_redetected_while_in_view"

    # ----- cikti
    def _state(self, tr, now):
        lc = self.cfg["lifecycle"]
        ev, ok, crit, stats = self.ver.evidence_level(tr, now, self.pose_mode)
        if tr["expired_ns"] is not None:
            st = "EXPIRED"
        elif now - tr["last_ns"] > int(lc["lost_after_s"] * 1e9):
            st = "LOST_TEMPORARY"
        else:
            st = ev
        return st, ev, ok, crit, stats

    def _obs_out(self, ob):
        return {"kind": ob.kind, "sensors": ob.sources, "rgb_confidence": _num(ob.rgb_conf),
                "rgb_status": ob.rgb_status, "thermal_support": ob.thermal, "warm_pixels": ob.warm_px,
                "bbox_uv": [int(v) for v in ob.bbox],
                "range_m": _num(ob.range_m, 3) if ob.depth_ok else None,
                "visible_extent_m": [_num(v, 3) for v in ob.extent_m] if ob.extent_m else None,
                "candidate_ids": ob.cand_ids, "hypothesis_ids": ob.hyp_ids,
                "visibility": vis_label(ob.edge, ob.occl), "edge_truncated": ob.edge,
                "occlusion_suspected": ob.occl, "foreground_occluder_fraction": _num(ob.occl_frac),
                "adjacent_occluder_fraction": _num(ob.adj_frac),
                "geometry": None if ob.geom is None else {
                    "extent_max_m": _num(ob.geom["extent_max_m"], 3),
                    "top_height_above_ground_m": _num(ob.geom["top_height_above_ground_m"], 3),
                    "plausible_for_human": ob.geom["plausible"]},
                "edge_guard": ob.edge_guard, "full_view_size_check": ob.size_check,
                "split": ob.split_from if isinstance(ob.split_from, str) else None}

    def _map_lookup(self, now):
        if self.map_tf is None:
            return None, "map_tf_not_configured"
        return self.map_tf.lookup(now)

    def _map_block(self, now, p_odom, C_odom):
        """V5: map cercevesinde konum. map -> odom TF sensor zaman damgasinda enterpole edilir; kovaryans =
        R C R^T + TF konum ve yaw belirsizligi. TF yoksa None (neden calibration.map_tf_lookup icinde)."""
        T, why = self._map_lookup(now)
        if T is None:
            return None
        mc = self.cfg["map"]
        return map_block(mc["map_frame_id"], now, T, p_odom, C_odom, mc["tf_sigma_xy_m"],
                         math.radians(mc["tf_sigma_yaw_deg"]), why)

    def _calibration(self, now):
        cam = self.cfg["camera"]
        _, why = self._map_lookup(now)
        _, pwhy = (None, "static_assumption") if self.pose_mode == "static_assumption" else self.poses.lookup(now)
        return {"camera_intrinsics_source": cam.get("source"), "intrinsics_fx_fy_cx_cy": cam["intrinsics_fx_fy_cx_cy"],
                "camera_extrinsics_base_from_camera_xyz_rpy": cam["base_from_camera_xyz_m"]
                + cam["base_from_camera_rpy_rad"],
                "odom_lookup_at_sensor_stamp": pwhy, "map_tf_lookup_at_sensor_stamp": why,
                "map_available": why in ("exact", "interpolated", "nearest_latest", "nearest_before_buffer"),
                "registration_validated": False}

    def _base_block(self, stamp, p_b, C_b, sources, measured):
        d = pos_block(self.cfg["frames"]["base_frame_id"], stamp, p_b, C_b, sources, measured)
        r3, rh = self.loc.robot_center_distances(p_b)
        d["robot_center_distance_m"] = _num(r3, 3)
        d["robot_center_horizontal_distance_m"] = _num(rh, 3)
        return d

    def _report(self, now, T_odom_cam, untracked, info, pose_info, touched=()):
        fr = self.cfg["frames"]
        lc = self.cfg["lifecycle"]
        targets = []
        for t, tr in self.tracks.items():
            if tr["expired_ns"] is not None and now - tr["expired_ns"] > int(lc["report_expired_for_s"] * 1e9):
                continue
            st, ev, ok, crit, stats = self._state(tr, now)
            vh = self.ver.valid_history(tr, now)
            cur = tr.get("cur_obs")
            last = tr["last_obs"]["ob"] if tr["last_obs"] else None
            ms = tr.get("model_sigma", self.cfg["observation"]["center_sigma_full_m"])
            P = tr["P"] + np.eye(3) * ms * ms        # fuzyon kovaryansi + merkez modeli tabani
            center_odom = pos_block(fr["odom_frame_id"], now, tr["x"], P,
                                    ["fused_track_estimate"] + sorted({s for h in vh for s in (
                                        ["rgb"] if h["rgb"] else []) + (["thermal"] if h["thermal"] else [])
                                        + (["depth"] if h["depth"] else [])}) + ["odometry"], t in touched)
            center_cam = surface_cam = surface_odom = center_base = surface_base = None
            if T_odom_cam is not None:
                Ti = np.linalg.inv(T_odom_cam)
                pc = Ti[:3, :3] @ tr["x"] + Ti[:3, 3]
                center_cam = pos_block(fr["optical_frame_id"], now, pc, Ti[:3, :3] @ P @ Ti[:3, :3].T,
                                       ["fused_track_estimate", "odometry"], t in touched)
                center_cam["range_m"] = _num(float(np.linalg.norm(pc)), 3)
                pb, Cb = self.loc.base_from_odom(T_odom_cam, tr["x"], P)
                center_base = self._base_block(now, pb, Cb, ["fused_track_estimate", "odometry"], t in touched)
            if last is not None and tr["last_obs"]["surface_o"] is not None:
                so = tr["last_obs"]["surface_o"]
                Rw = None if T_odom_cam is None else T_odom_cam[:3, :3]
                surface_odom = {"frame_id": fr["odom_frame_id"], "stamp_ns": int(tr["last_ns"]),
                                "xyz_m": [_num(v, 3) for v in so], "sources": last.sources,
                                "measured_this_frame": cur is not None}
                if cur is not None and cur.depth_ok and Rw is not None:
                    surface_cam = pos_block(fr["optical_frame_id"], now, cur.surface_c, cur.cov_surface_c,
                                            cur.sources, True)
                    surface_odom["covariance_m2"] = cov_out(Rw @ cur.cov_surface_c @ Rw.T)
                    sb, Csb = self.loc.base_from_camera(cur.surface_c, cur.cov_surface_c)
                    surface_base = self._base_block(now, sb, Csb, cur.sources, True)
            c_sig = None
            if center_base is not None:
                c_sig = self.loc.horizontal_distance_sigma(np.array(center_base["xyz_m"], float),
                                                           np.array(center_base["covariance_m2"], float))
            near = cur.nearest_h_m if (cur is not None and cur.depth_ok) else None
            near_sig = cur.nearest_sigma_m if near is not None else None
            if info.get("new_window_frame") and self.window:
                self.window[-1]["targets"][tr["id"]] = {
                    "exists": True, "lost": st in ("LOST_TEMPORARY", "EXPIRED"), "observed": cur is not None,
                    "sensors": list(cur.sources) if cur is not None else [],
                    "center_h": center_base["robot_center_horizontal_distance_m"] if (
                        center_base is not None and cur is not None) else None,
                    "center_sigma": c_sig, "nearest_h": near, "nearest_sigma": near_sig,
                    "extent": cur.geom["extent_max_m"] if (cur is not None and cur.geom is not None) else None}
            approach = self.appr.evaluate(self.window, tr["id"]) if self.window else None
            rgb_n = sum(1 for h in vh if h["rgb"])
            th_n = sum(1 for h in vh if h["thermal"])
            confs = [h["conf"] for h in vh if h["conf"] is not None]
            target = {
                "target_id": tr["id"],
                "state": st,
                "evidence_level": ev,
                "observed_this_frame": cur is not None,
                "confidence_score": _num(self.ver.score(vh), 3),
                "sensors_used": sorted({s for h in vh for s in (["rgb"] if h["rgb"] else []) + (
                    ["thermal"] if h["thermal"] else []) + (["depth"] if h["depth"] else [])}) + ["odometry"],
                "rgb": {"last_confidence": _num(last.rgb_conf) if last is not None else None,
                        "max_confidence_valid": _num(max(confs)) if confs else None,
                        "mean_confidence_valid": _num(float(np.mean(confs))) if confs else None,
                        "rgb_observation_count": rgb_n},
                "thermal": {"thermal_observation_count": th_n,
                            "thermal_support_ratio": _num(th_n / len(vh)) if vh else None,
                            "last_thermal_support": last.thermal if last is not None else None,
                            "last_warm_pixels": last.warm_px if last is not None else None,
                            "thermal_only": rgb_n == 0},
                "distance": {"range_to_center_m": center_cam["range_m"] if center_cam else None,
                             "last_measured_surface_range_m": _num(last.range_m, 3) if (
                                 last is not None and last.depth_ok) else None,
                             "robot_center_frame_id": fr["base_frame_id"],
                             "robot_center_to_estimated_center_m":
                                 center_base["robot_center_distance_m"] if center_base else None,
                             "robot_center_to_estimated_center_horizontal_m":
                                 center_base["robot_center_horizontal_distance_m"] if center_base else None,
                             "robot_center_to_measured_surface_m":
                                 surface_base["robot_center_distance_m"] if surface_base else None,
                             "robot_center_to_measured_surface_horizontal_m":
                                 surface_base["robot_center_horizontal_distance_m"] if surface_base else None,
                             "robot_center_to_estimated_center_horizontal_sigma_m": _num(c_sig, 3),
                             "robot_center_to_nearest_surface_horizontal_m": _num(near, 3),
                             "robot_center_to_nearest_surface_horizontal_sigma_m": _num(near_sig, 3)},
                "image": ({"stamp_ns": int(tr["last_ns"]), "image_hw": [self.H, self.W], **self._obs_out(last)}
                          if last is not None else None),
                "visibility": {"status": vis_label(last.edge, last.occl) if last is not None else None,
                               "edge_truncated": last.edge if last is not None else None,
                               "occlusion_suspected": last.occl if last is not None else None,
                               "in_view_predicted": tr.get("in_view") if cur is None else True,
                               "from_stamp_ns": int(tr["last_ns"])},
                "observations": {"first_seen_ns": int(tr["first_ns"]), "last_seen_ns": int(tr["last_ns"]),
                                 "age_since_last_seen_s": _num((now - tr["last_ns"]) / 1e9, 3),
                                 "total_observation_count": len(tr["hist"]),
                                 "valid_observation_count": stats["valid_observations"],
                                 "rgb_thermal_observation_count": stats["rgb_thermal_observations"],
                                 "thermal_only_observation_count": sum(1 for h in vh if h["thermal"] and not h["rgb"]),
                                 "valid_time_span_s": _num(stats["time_span_s"], 3),
                                 "viewpoint_spread_deg": _num(stats["viewpoint_spread_deg"], 2),
                                 "camera_baseline_m": _num(stats["baseline_m"], 3),
                                 "consecutive_visible_misses": tr["visible_misses"],
                                 "reacquired_count": tr["reacquired"],
                                 "observation_validity_s": lc["observation_validity_s"]},
                "position": {"estimated_center": {"odom": center_odom, "camera": center_cam, "base": center_base,
                                                  "method": "surface + center_offset along viewing ray, "
                                                            "static-target Kalman fusion in odom"},
                             "measured_surface": {"odom": surface_odom, "camera": surface_cam, "base": surface_base}},
                "verification": {"status": ev, "confirmed": ok, "criteria": crit,
                                 "expire_reason": tr["expire_reason"]},
                "approach": approach,
                "semantic_confirmed": False,
                "registration_validated": False,
                "motion_authorized": False,
                "position_map_m": self._map_block(now, tr["x"], P),
                "position_world_m": None,
                "calibration": self._calibration(now),
                "size_check": {"status": size_status(tr, self.cfg.get("v5", {})),
                               "full_view_observations": tr.get("full_view_n", 0),
                               "full_view_human_size_verified": bool(tr.get("size_verified")),
                               "max_full_view_extent_m": _num(tr.get("max_full_view_extent_m"), 3),
                               "min_required_m": self.cfg.get("v5", {}).get("min_full_view_extent_m")},
            }
            targets.append(target)
        order = {s: i for i, s in enumerate(("MULTI_OBSERVATION_CONFIRMED", "RGB_THERMAL", "THERMAL_ONLY",
                                             "LOST_TEMPORARY", "EXPIRED"))}
        targets.sort(key=lambda d: (order[d["state"]], -(d["confidence_score"] or 0), d["target_id"]))
        un = []
        for ob, why in untracked:
            o = self._obs_out(ob)
            o["reason"] = why
            if ob.depth_ok:
                o["surface_camera"] = pos_block(fr["optical_frame_id"], now, ob.surface_c, ob.cov_surface_c,
                                                ob.sources, True)
                sb, Csb = self.loc.base_from_camera(ob.surface_c, ob.cov_surface_c)
                o["surface_base"] = self._base_block(now, sb, Csb, ob.sources, True)
            un.append(o)
        return targets, un, info


def load_tracking_config(path):
    p = Path(path).resolve()
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != TRACKING_SCHEMA:
        raise ValueError(f"tracking config schema_version != {TRACKING_SCHEMA}")
    return p, cfg


class TrackedGroundRuntime:
    """V2 PerceptionRuntime (yalnizca kara) + GroundTargetTracker. Arayuz V3 ile aynidir."""

    def __init__(self, tracking_config="tracking_config.json", runtime=None, pose_mode="odometry"):
        if isinstance(tracking_config, dict):
            self.cfg, base = copy.deepcopy(tracking_config), Path.cwd()
        else:
            p, self.cfg = load_tracking_config(tracking_config)
            base = p.parent
        if pose_mode not in ("odometry", "static_assumption"):
            raise ValueError("pose_mode must be 'odometry' or 'static_assumption'")
        self.rt = runtime or PerceptionRuntime(base / self.cfg["runtime_config"], sources=("ground",))
        self.profile = self.cfg["runtime_profile"]
        self.tracker = GroundTargetTracker(self.cfg)
        self.tracker.pose_mode = pose_mode
        self.pose_mode = pose_mode

    def add_odometry(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        return self.tracker.poses.add(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)

    def add_transform(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        """V5: zaman damgali TF. map -> rescue_ugv/odom (SLAM) bu tampona; odom -> chassis add_odometry'ye gider."""
        fr = self.cfg["frames"]
        if frame_id == fr["odom_frame_id"] and child_frame_id == fr["base_frame_id"]:
            return self.add_odometry(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)
        if self.tracker.map_tf is None:
            return False, "map_tf_not_configured"
        return self.tracker.map_tf.add(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)

    def step(self, stamp_ns, rgb=None, thermal=None, depth=None, sensor_stamps_ns=None, calibration=None,
             profile=None):
        out = self.rt.infer("ground", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                            sensor_stamps_ns=sensor_stamps_ns, calibration=calibration,
                            profile=profile or self.profile)
        t0 = time.perf_counter()
        st = out["sensor_status"]
        Tck = thermal if st["thermal"] == "ok" else None
        D = None
        if st["depth"] == "ok":
            D = depth.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
        if self.pose_mode == "static_assumption":
            T, pinfo = np.eye(4), "static_assumption"
        else:
            T, pinfo = self.tracker.poses.lookup(int(stamp_ns))
        h = hashlib.blake2b(digest_size=16)
        for k, a in (("rgb", rgb), ("thermal", thermal), ("depth", depth)):
            h.update(k.encode())
            if a is not None and st[k] in ("ok", "invalid"):
                h.update(np.ascontiguousarray(a).tobytes())
        targets, untracked, info = self.tracker.update(out, Tck, D, stamp_ns, T, pinfo,
                                                       content_hash=("content", h.hexdigest()))
        fr = self.cfg["frames"]
        out["targets"] = targets
        out["untracked_observations"] = untracked
        out["tracking"] = {
            "schema_version": OUTPUT_SCHEMA,
            "pose_mode": self.pose_mode,
            "pose_status": "ok" if T is not None else "unavailable",
            "pose_lookup": pinfo,
            "pose_stamp_ns": int(stamp_ns),
            "odom_frame_id": fr["odom_frame_id"], "base_frame_id": fr["base_frame_id"],
            "camera_frame_id": fr["camera_frame_id"], "optical_frame_id": fr["optical_frame_id"],
            "duplicate_frame": info["duplicate_frame"], "duplicate_reason": info["duplicate_reason"],
            "out_of_order_frame": info["out_of_order_frame"],
            "map_frame_id": (self.cfg.get("map") or {}).get("map_frame_id"),
            "map_tf_lookup": self.tracker._map_lookup(int(stamp_ns))[1],
            "frames_processed": self.tracker.frames_processed,
            "target_count": len(targets),
            "confirmed_count": sum(1 for t in targets if t["state"] == "MULTI_OBSERVATION_CONFIRMED"),
            "latency_ms": _num((time.perf_counter() - t0) * 1000, 3),
            "total_latency_ms": _num(out["latency_ms"]["total"] + (time.perf_counter() - t0) * 1000, 3),
            "motion_authorized": False,
        }
        return out
