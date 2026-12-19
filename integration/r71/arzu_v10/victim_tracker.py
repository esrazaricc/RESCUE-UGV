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
from active_observation import ActiveObservationWindow
from victim_localizer import PoseBuffer, VictimLocalizer, cov_out, map_block, pos_block, axial_interval

TRACKING_SCHEMA = "rescue_target_tracking_v3"      # tracking_config.json semasi (degismedi)
RUNTIME_VERSION = "ARZU_PERCEPTION_RUNTIME_V7"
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
              "last_obs": None, "max_conf": None, "co_obs": set(), "ambig_ns": None, "ambig_events": 0,
              "merged_ids": [], "dup_of": None}
        self.tracks[tid] = tr
        return tr

    def _push_meas(self, tr, z, R):
        zh = tr.setdefault("z_hist", [])
        zh.append((z.copy(), R.copy()))
        del zh[:-int((self.cfg.get("identity") or {}).get("spread_window", 20))]

    def _geom_reliable(self, ob):
        """V9.2: guvenilir geometrik gozlem = derinlikli, kenarda kesik / ortulu / birlesik olmayan, govdenin tam boyu
        gorunen (govde modeli 'full_length') yatan kazazede gozlemi. Uctan bakis ve kismi gorunum guvenilir sayilmaz."""
        mc = self.cfg.get("target_memory") or {}
        cm = getattr(ob, "center_model", None)
        return bool(ob.depth_ok and cm is not None and not ob.edge and not ob.occl
                    and not str(ob.kind or "").startswith("merged")
                    and cm.get("posture") in mc.get("reliable_postures", ("lying", "lying_side"))
                    and cm.get("mode") in mc.get("reliable_modes", ("full_length",)))

    def _memory_update(self, tr, ob, z, R, now, cam_pos):
        """V9.2 hedef bellegi (Esra 17.12.2026). Durgun hedef Kalman filtresi ayni bakistan gelen sistematik merkez
        hatasini bagimsiz gurultu gibi biriktirir; yanlis siniflanan (ornegin yandan bakarken dar gorunen govdenin
        'end_on' sayilmasi) guvenilmez gozlemler bellegi tasir, sonraki guvenilir gozlem ancak yavas duzeltir.
          * bellek henuz guvenilir gozlemle kurulmamissa (capasiz) ve guvenilir geometrik gozlem bellekle celisirse
            (xy Mahalanobis d2 > gate_chi2): bellek bu guncel gozlemden
            yeniden kurulur (x = z, P = R; olcum sacilimi gecmisi korunur) -> 'reanchored'
          * bellek guvenilir gozlemle kurulmussa ve guvenilmez gozlem onunla celisirse: konum guncellenmez (gozlem
            kanit olarak sayilmaya devam eder) -> 'held'
          * aksi halde onceki gibi Kalman guncellemesi -> 'fused' (capali bellekte iki guvenilir bakis birlesir)
        Celiski kapisi yalniz bellek karari icindir; iliskilendirme, dogrulama ve 0.30 m eslestirme degismez."""
        mc = self.cfg.get("target_memory") or {}
        if not mc.get("enabled"):
            self._kalman_update(tr, z, R)
            return "fused"
        rel = self._geom_reliable(ob)
        dv = (z - tr["x"])[:2]
        d2 = float(dv @ np.linalg.solve((tr["P"] + R)[:2, :2], dv))
        incons = d2 > mc["gate_chi2"]
        st = tr.setdefault("mem_stats", {"reanchored": 0, "held": 0, "last": None, "last_d2": None})
        if rel and incons and (tr.get("mem_anchor") is None or mc.get("reanchor_when_anchored", False)):
            tr["x"], tr["P"] = z.copy(), R.copy()   # olcum sacilimi gecmisi (V6 yanlis eslesme korumasi) korunur
            tr["views"] = []                       # V6.3 cok bakis kayitlari eski bellege aitti
            act = "reanchored"
        elif (not rel) and incons and tr.get("mem_anchor") is not None:
            act = "held"
        else:
            self._kalman_update(tr, z, R)
            act = "fused"
        if rel and act != "held":
            tr["mem_anchor"] = {"ns": int(now), "cam_xy": [float(v) for v in cam_pos[:2]]}
        if act != "fused":
            st[act] += 1
        st["last"], st["last_d2"] = act, round(d2, 3)
        return act

    @staticmethod
    def _kalman_update(tr, z, R):
        S = tr["P"] + R
        K = tr["P"] @ np.linalg.inv(S)
        tr["x"] = tr["x"] + K @ (z - tr["x"])
        tr["P"] = (np.eye(3) - K) @ tr["P"]
        tr["P"] = (tr["P"] + tr["P"].T) / 2

    def _trim_hist(self, hist):
        """V6.2 (Esra onayi 15.12.2026, Sahra VIEW03 OBSERVE teshisi): gecmis max_history'yi asinca once AYNI BAKIS
        NOKTASINDAN alinmis ardisik kayitlarin eskisi dusurulur (kamera konumu farki <= approach.stationary_max_translation_m;
        yeni kayit RGB+termal destegi bakimindan eskisinden zayif degilse). Boylece duran robotun gurultulu (benzersiz)
        kareleri yaklasma sirasindaki farkli bakis acilarini silmez. Boyle bir cift yoksa V6.1 gibi en eski kayit duser.
        Esikler, 60 s gozlem gecerliligi, TTL, donmus sensor ve kimlik kontrolleri degismedi."""
        mh = self.cfg["lifecycle"]["max_history"]
        tol = self.cfg["approach"]["stationary_max_translation_m"]
        while len(hist) > mh:
            drop = 0
            for i in range(len(hist) - 1, 0, -1):
                a, b = hist[i - 1], hist[i]
                if (a["cam"] is not None and b["cam"] is not None
                        and float(np.linalg.norm(np.asarray(b["cam"]) - np.asarray(a["cam"]))) <= tol
                        and (bool(b["rgb"] and b["thermal"]) >= bool(a["rgb"] and a["thermal"]))):
                    drop = i - 1
                    break
            hist.pop(drop)

    def _mv_solve(self, views):
        """V6.3: kayitli bakislarin (odom) gorunen araliklari ve bos alan sinirlari, en uzun gorunen bakisin eksenine
        izdusurulup birlestirilir. Eksen acisi / yanal kayma uymayan bakis kullanilmaz. Donus: (rc, re, merkez, sigma,
        kullanilan bakis sayisi, ayrinti) ya da None (tutarsiz)."""
        bm = self.cfg["body_model"]
        mv = bm["multi_view"]
        ref = max(views, key=lambda g: g["a1"] - g["a0"])
        rc, re = ref["c0"], ref["e1"]
        rp = np.array([-re[1], re[0]])
        cmax_ang = math.cos(math.radians(mv["max_axis_angle_deg"]))
        V0, V1, lo, hi, n = np.inf, -np.inf, None, None, 0
        for g in views:
            cs = float(g["e1"] @ re)
            if abs(cs) < cmax_ang or abs(float((g["c0"] - rc) @ rp)) > mv["max_lateral_offset_m"]:
                continue
            n += 1
            sg = 1.0 if cs >= 0 else -1.0

            def pr(s, g=g):
                return float((g["c0"] + g["e1"] * s - rc) @ re)
            A = sorted((pr(g["a0"]), pr(g["a1"])))
            V0, V1 = min(V0, A[0]), max(V1, A[1])
            for bnd, sd in ((g["hi"], 1.0), (g["lo"], -1.0)):
                if bnd is None:
                    continue
                pb = pr(bnd)
                if sd * sg > 0:
                    hi = pb if hi is None else min(hi, pb)
                else:
                    lo = pb if lo is None else max(lo, pb)
        sol = axial_interval(V0, V1, lo, hi, bm["length_m"], bm["length_sigma_m"],
                             bm["free_space"]["inconsistency_tolerance_m"])
        if sol is None:
            return None
        return rc, re, sol[0], sol[1], n, {"visible": [V0, V1], "lo": lo, "hi": hi}

    def _multi_view(self, tr, ob, T_odom_base, cam_pos):
        """V6.3 cok bakisli govde merkezi. Gozlem ize BAGLANDIKTAN SONRA cagrilir (iliskilendirme ve yeni iz karari V6.2
        ile ayni kalir). Guvenilir (gorunen boy >= min_visible_length_m, mesafe <= max_range_m, end_on olmayan) yatan
        gozlemin ekseni, gorunen araligi ve bos alan sinirlari odom'da saklanir; ayni bakis noktasindan (capa kamera
        konumuna <= stationary_max_translation_m) gelen yeni kayit oncekinin yerine gecer, celisen bakis eklenmez.
        En az min_views bakis varsa birlesik cozum, yoksa yalniz bu gozlemin tek bakis cozumu kullanilir; merkezin yalniz
        eksen bileseni ve eksen sigmasi degisir, o da yeni sigma gozlemin kendi eksen sigmasindan kucukse.
        True: gozlemin merkezi degisti."""
        bm = self.cfg.get("body_model") or {}
        mv = bm.get("multi_view") or {}
        cm = getattr(ob, "center_model", None)
        if not mv.get("enabled") or cm is None or T_odom_base is None:
            return False
        views = tr.setdefault("views", [])
        R2, t2 = T_odom_base[:2, :2], T_odom_base[:2, 3]
        ext = cm.get("extent")
        clean = bool(not ob.edge and not str(ob.kind or "").startswith("merged"))
        reliable = bool(ext is not None and clean and cm.get("posture") == "lying"
                        and cm.get("mode") in ("partial_side", "full_length")
                        and ext["a1"] - ext["a0"] >= mv["min_visible_length_m"]
                        and math.hypot(*ext["c0"]) <= mv["max_range_m"])
        if not reliable:          # yalniz guvenilir (kenarda kesik/birlesik olmayan, duz yatan) gozlem saklanir, duzeltilir
            return False
        if reliable:
            e1 = R2 @ np.asarray(ext["e1"], float)
            v = {"c0": R2 @ np.asarray(ext["c0"], float) + t2, "e1": e1, "a0": ext["a0"], "a1": ext["a1"],
                 "lo": ext["lo"], "hi": ext["hi"], "cam": np.asarray(cam_pos[:2], float).copy()}
            same = bool(views) and float(np.linalg.norm(views[-1]["cam"] - v["cam"])) <= \
                self.cfg["approach"]["stationary_max_translation_m"]
            if same:                        # bakis noktasi capasi korunur (yavas ilerlemede zincirlenmez)
                v["cam"] = views[-1]["cam"]
            cand = (views[:-1] if same else views) + [v]
            if self._mv_solve(cand) is not None:
                views[:] = cand[-int(mv["max_views"]):]
            else:
                tr["mv_rejected"] = tr.get("mv_rejected", 0) + 1
        sol = self._mv_solve(views) if len(views) >= mv["min_views"] else None
        if sol is not None and sol[4] >= mv["min_views"]:
            rc, re, ca, sig_f, n, det = sol
            re_b = R2.T @ re
            rc_b = R2.T @ (rc - t2)
            kind = "free_space_multi_view"
        elif reliable and ext.get("single_view") is not None:
            # tek bakis: gorunen ucun otesindeki bos alan siniri (yalniz guvenilir, ize baglanmis gozlemde)
            re_b, rc_b = np.asarray(ext["e1"], float), np.asarray(ext["c0"], float)
            ca, sig_f = ext["single_view"]
            n, det = 1, {"lo": ext["lo"], "hi": ext["hi"]}
            kind = "free_space_single_view"
        else:
            return False
        Rbc, tbc = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
        cb = Rbc @ ob.center_c + tbc
        Cm = Rbc @ ob.center_model_cov_c @ Rbc.T
        rp_b = np.array([-re_b[1], re_b[0]])
        s0 = bm["residual_sigma_m"]
        own_var = float(re_b @ Cm[:2, :2] @ re_b)
        new_var = sig_f ** 2 + s0 ** 2
        if new_var >= own_var:
            return False
        shift = ca - float((cb[:2] - rc_b) @ re_b)
        cb = cb.copy()
        cb[:2] += re_b * shift
        B = np.stack([re_b, rp_b], axis=1)
        M = B.T @ Cm[:2, :2] @ B
        M[0, 0], M[0, 1], M[1, 0] = new_var, 0.0, 0.0
        Cm = Cm.copy()
        Cm[:2, :2] = B @ M @ B.T
        Cm[:2, 2] = Cm[2, :2] = 0.0
        ob.center_c = Rbc.T @ (cb - tbc)
        ob.center_model_cov_c = Rbc.T @ Cm @ Rbc
        ob.cov_center_c = ob.cov_surface_c + ob.center_model_cov_c
        C2 = Cm[:2, :2]
        rh = cb[:2] / max(float(np.linalg.norm(cb[:2])), 1e-9)
        cm = dict(cm)
        cm.update(center_base=[float(x) for x in cb],
                  sigma_center_h_m=float(np.sqrt(max(np.linalg.eigvalsh(C2).max(), 0.0))),
                  sigma_radial_m=float(np.sqrt(max(float(rh @ C2 @ rh), 0.0))),
                  axial_constraint=kind,
                  multi_view={"views": int(n), "axial_shift_m": float(shift), "sigma_axial_m": float(np.sqrt(new_var)),
                              "lo_bound": det["lo"] is not None, "hi_bound": det["hi"] is not None})
        ob.center_model = cm
        return True

    def _visible_ratio(self, tr, cm):
        """V7: gorunen govde orani (0-1). Yatan: govde ekseni boyunca gorunen boy / L; cok bakista saklanan bakislarin
        gorunen araliklarinin birlesimi (odom, en uzun bakisin ekseni) kullanilir. Oturan: bakisa dik gorunen genislik /
        oturan govde eni ile zeminden ust yukseklik / oturan ust yukseklik oranlarinin carpimi (yaklasik)."""
        bm = self.cfg.get("body_model") or {}
        oc = self.cfg.get("occlusion_report") or {}
        if cm.get("posture") == "upright_or_sitting":
            cw, top = cm.get("cross_width_m"), cm.get("top_m")
            if cw is None or top is None:
                return None, None
            r = min(1.0, cw / oc.get("sitting_width_m", 0.66)) * min(1.0, top / oc.get("sitting_top_m", 0.95))
            return float(r), "sitting_cross_width_x_height"
        L = bm.get("length_m", 1.76)
        lv = cm.get("visible_length_m")
        if lv is None:
            return None, None
        best = float(lv)
        views = tr.get("views") or []
        if len(views) >= 2:
            ref = max(views, key=lambda v: v["a1"] - v["a0"])
            e = np.asarray(ref["e1"], float)
            iv = []
            for v in views:
                p0 = (np.asarray(v["c0"]) + np.asarray(v["e1"]) * v["a0"]) @ e
                p1 = (np.asarray(v["c0"]) + np.asarray(v["e1"]) * v["a1"]) @ e
                iv.append((min(p0, p1), max(p0, p1)))
            iv.sort()
            tot, cur = 0.0, list(iv[0])
            for a, b in iv[1:]:
                if a <= cur[1]:
                    cur[1] = max(cur[1], b)
                else:
                    tot += cur[1] - cur[0]
                    cur = [a, b]
            tot += cur[1] - cur[0]
            best = max(best, float(tot))
        return float(min(1.0, best / L)), ("lying_axis_union_of_views" if len(views) >= 2 else "lying_axis_single_view")

    def _center_estimation(self, tr, P=None, T_odom_cam=None):
        """V6.3 cikti ozeti: son gozlemin merkez kestirim kipi ve cok bakisli birlesim bilgisi (yalniz bilgi).
        V7 (Esra 16.12.2026, madde 3): gorunen govde orani, merkez belirsizligi ve alternatif bakis ihtiyaci."""
        last = tr["last_obs"]["ob"] if tr["last_obs"] else None
        cm = getattr(last, "center_model", None) if last is not None else None
        if cm is None:
            return None
        ext, mvi = cm.get("extent"), cm.get("multi_view")
        ms = tr.get("mem_stats") or {}
        out = {"posture": cm.get("posture"), "mode": cm.get("mode"),
               "target_memory": {"anchored_by_reliable_geometry": tr.get("mem_anchor") is not None,
                                 "last_update": ms.get("last"), "reanchored": ms.get("reanchored", 0),
                                 "held_inconsistent_unreliable": ms.get("held", 0)},
               "axial_constraint": cm.get("axial_constraint", "none"),
               "free_space_reasons": None if ext is None else {"near_end": ext["lo_reason"], "far_end": ext["hi_reason"]},
               "views_used": mvi["views"] if mvi else 0,
               "stored_views": len(tr.get("views", [])),
               "rejected_inconsistent_views": tr.get("mv_rejected", 0),
               "sigma_axial_m": _num(mvi["sigma_axial_m"], 3) if mvi else None,
               "sigma_center_h_m": _num(cm.get("sigma_center_h_m"), 3)}
        oc = self.cfg.get("occlusion_report") or {}
        if not oc.get("enabled"):
            return out
        ratio, how = self._visible_ratio(tr, cm)
        r95 = None
        if P is not None:
            ev = np.linalg.eigvalsh(P[:2, :2])
            r95 = float(math.sqrt(5.991 * max(float(ev.max()), 0.0)))
        occl = bool(getattr(last, "occl", False))
        edge = bool(getattr(last, "edge", False))
        frac = (self.cfg.get("body_model") or {}).get("full_length_fraction", 0.85)
        partial = bool(occl or edge or (ratio is not None and ratio < frac))
        reasons = []
        if occl:
            reasons.append("occlusion_suspected")
        if edge:
            reasons.append("edge_truncated")
        if ratio is not None and ratio < frac:
            reasons.append("visible_body_ratio_below_full_view")
        unknown = []
        if ext is not None and cm.get("axial_constraint", "none") != "free_space_multi_view":
            for side, why, sgn in (("near_end", ext["lo_reason"], -1.0), ("far_end", ext["hi_reason"], 1.0)):
                if why not in ("free_adjacent", "free_after_occluder"):
                    unknown.append((side, sgn))
        lim = oc.get("max_center_95_radius_m", 0.30)
        need = bool(partial and r95 is not None and r95 > lim)
        alt = {"required": need, "reasons": (reasons + ([f"center_95_radius_above_{lim:.2f}_m"] if need else [])),
               "unknown_body_ends": [s for s, _ in unknown], "suggested_view_direction_odom": None,
               "rule": f"kismi gorunum ve merkez %95 yatay yaricapi > {lim:.2f} m"}
        if need and T_odom_cam is not None and ext is not None and unknown and cm.get("posture") != "upright_or_sitting":
            # bilgi: bilinmeyen govde ucu tarafina dogru, mevcut bakisla govde ekseni arasindaki aciortay (odom, birim)
            R2 = (T_odom_cam @ np.linalg.inv(self.T_base_cam))[:2, :2]
            e_o = R2 @ np.asarray(ext["e1"], float)
            cam_dir = T_odom_cam[:2, 3] - tr["x"][:2]
            cam_dir = cam_dir / max(float(np.linalg.norm(cam_dir)), 1e-9)
            d = cam_dir + e_o * unknown[0][1]
            if float(np.linalg.norm(d)) > 1e-6:
                d = d / float(np.linalg.norm(d))
                alt["suggested_view_direction_odom"] = [_num(d[0], 3), _num(d[1], 3)]
        out.update(visible_body_ratio=_num(ratio, 3), visible_body_ratio_method=how, partial_view=partial,
                   center_uncertainty={"sigma_center_h_m": _num(cm.get("sigma_center_h_m"), 3),
                                       "track_horizontal_95_radius_m": _num(r95, 3)},
                   alternative_view=alt)
        return out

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
        self._trim_hist(tr["hist"])
        tr["last_obs"] = {"ob": ob, "surface_o": surf_o}
        oc = self.cfg["observation"]
        if ob.depth_ok:      # merkez modeli hatasi sistematiktir; tekrar gozlemle azalmaz -> raporda taban olarak eklenir
            if getattr(ob, "center_model", None):          # V6 govde modeli: modelin kendi sistematik sigmasi
                tr["model_sigma"] = ob.center_model["sigma_center_h_m"]
            else:
                tr["model_sigma"] = oc["center_sigma_partial_m"] if (ob.edge or ob.occl) else oc["center_sigma_full_m"]
        if ob.rgb_conf is not None:
            tr["max_conf"] = ob.rgb_conf if tr["max_conf"] is None else max(tr["max_conf"], ob.rgb_conf)
        if ob.size_check:                       # V5: tam gorunen gozlemde insan boyutu
            tr["size_verified"] = True
        if ob.size_check is not None and ob.geom is not None:
            tr["max_full_view_extent_m"] = max(tr.get("max_full_view_extent_m") or 0.0, ob.geom["extent_max_m"])
            tr["full_view_n"] = tr.get("full_view_n", 0) + 1
            tr["consistent_n"] = tr.get("consistent_n", 0) + (1 if ob.size_check else 0)

    def update(self, out, Tck, D, stamp_ns, T_odom_base, pose_info, content_hash=None):
        """out: V2 cikti sozlugu (kara). Tck: ham centikelvin (veya None), D: metre (gecersiz NaN) veya None.
        content_hash: ham sensor baytlarinin ozeti; ayni icerik farkli zaman damgasiyla gelse de yeni gozlem sayilmaz."""
        lc = self.cfg["lifecycle"]
        now = int(stamp_ns)
        key = (now, tuple(sorted((k, v) for k, v in out["sensor_stamps_ns"].items())))
        info = {"duplicate_frame": False, "duplicate_reason": None, "out_of_order_frame": False}
        dup = "same_sensor_stamps" if key in self.seen_frames else (
            "same_sensor_content" if content_hash is not None and content_hash in self.seen_frames else None)
        if (dup == "same_sensor_content" and self.cfg.get("approach", {}).get("content_repeat_policy") == "v6"
                and (self.last_stamp is None or now > self.last_stamp)):
            return self._content_repeat(now, out, T_odom_base, pose_info, info)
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
        self.last_unique_T = None if T_odom_base is None else T_odom_base.copy()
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
                        for tt in (t, t2):                       # V6: kesin kimlik yerine dogrulama gerektir
                            self.tracks[tt]["ambig_ns"] = now
                            self.tracks[tt]["ambig_events"] += 1
                        break
        cam_pos = tw.copy()
        touched = set()
        for i, (ob, z, R, surf_o) in enumerate(meas):
            if i in ambiguous:
                untracked.append((ob, "ambiguous_between_close_targets"))
                continue
            if i in assigned:
                tr = self.tracks[assigned[i]]
                if self._multi_view(tr, ob, T_odom_base, cam_pos):        # V6.3: cok bakisli govde merkezi
                    z, R = Rw @ ob.center_c + tw, Rw @ ob.cov_center_c @ Rw.T
                if self._memory_update(tr, ob, z, R, now, cam_pos) != "held":   # V9.2 hedef bellegi
                    self._push_meas(tr, z, R)
            elif ob.thermal and ob.edge_guard and not v5.get("edge_observation_can_create_target", True):
                untracked.append((ob, "edge_truncated_no_new_target"))
                continue
            elif ob.thermal:
                tr = self._new_track(z, R, now)
                if self._multi_view(tr, ob, T_odom_base, cam_pos):          # V6.3: iz acildiktan sonra
                    z, R = Rw @ ob.center_c + tw, Rw @ ob.cov_center_c @ Rw.T
                    tr["x"], tr["P"] = z.copy(), R.copy()
                if self._geom_reliable(ob):                                  # V9.2: bellek capasi
                    tr["mem_anchor"] = {"ns": int(now), "cam_xy": [float(v) for v in cam_pos[:2]]}
                self._push_meas(tr, z, R)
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
        depth_touched = [tr_id for tr_id in touched if self.tracks[tr_id].get("cur_obs") is not None
                         and self.tracks[tr_id]["cur_obs"].depth_ok]
        for a_ in depth_touched:                                  # V6: ayni karede ayri gozlemle guncellenenler
            self.tracks[a_]["co_obs"].update(b_ for b_ in depth_touched if b_ != a_)
        self._merge_fragments(now)
        self._age(now, T_odom_cam, D, touched)
        return self._report(now, T_odom_cam, untracked, info, pose_info, touched)

    def _merge_fragments(self, now):
        """V6 kimlik sozlesmesi: hic ayni karede ayri gozlemle gorulmemis (co_obs) ve merkezleri identity.merge_m
        icinde olan iki iz ayni kazazedenin parcalaridir -> genc iz eski ize birlestirilir (ID: eski iz). merge_m ile
        duplicate_m arasindakiler birlestirilmez; genc ize 'possible_duplicate_of' yazilir ve dogrulama gerekir."""
        ic = self.cfg.get("identity")
        if not ic:
            return
        alive = [t for t, tr in self.tracks.items() if tr["expired_ns"] is None]
        for tr in self.tracks.values():
            tr["dup_of"] = None
        for i, a_ in enumerate(alive):
            for b_ in alive[i + 1:]:
                A, B = self.tracks.get(a_), self.tracks.get(b_)
                if A is None or B is None or b_ in A["co_obs"]:
                    continue
                dd = float(math.hypot(*(A["x"][:2] - B["x"][:2])))
                old_, young = (A, B) if A["first_ns"] <= B["first_ns"] else (B, A)
                if dd <= ic["merge_m"]:
                    S = old_["P"] + young["P"]
                    K = old_["P"] @ np.linalg.inv(S)
                    old_["x"] = old_["x"] + K @ (young["x"] - old_["x"])
                    old_["P"] = (np.eye(3) - K) @ old_["P"]
                    old_["hist"] = sorted(old_["hist"] + young["hist"], key=lambda h: h["ns"])
                    self._trim_hist(old_["hist"])
                    old_["last_ns"] = max(old_["last_ns"], young["last_ns"])
                    if young["last_ns"] >= old_["last_ns"] and young.get("last_obs"):
                        old_["last_obs"] = young["last_obs"]
                    old_["co_obs"] |= young["co_obs"]
                    old_["z_hist"] = (old_.get("z_hist", []) + young.get("z_hist", []))[
                        -int((self.cfg.get("identity") or {}).get("spread_window", 20)):]
                    old_["merged_ids"] += [young["id"]] + young["merged_ids"]
                    old_["size_verified"] = bool(old_.get("size_verified") or young.get("size_verified"))
                    old_["full_view_n"] = old_.get("full_view_n", 0) + young.get("full_view_n", 0)
                    old_["consistent_n"] = old_.get("consistent_n", 0) + young.get("consistent_n", 0)
                    if young.get("cur_obs") is not None:
                        old_["cur_obs"] = young["cur_obs"]
                    for tr in self.tracks.values():
                        if young["id"] in tr["co_obs"]:
                            tr["co_obs"].discard(young["id"])
                            tr["co_obs"].add(old_["id"])
                    del self.tracks[young["id"]]
                elif dd <= ic["duplicate_m"]:
                    young["dup_of"] = old_["id"]

    def _identity(self, tr, now):
        ic = self.cfg.get("identity") or {}
        hold = int(ic.get("ambiguity_hold_s", 3.0) * 1e9)
        ambig = tr["ambig_ns"] is not None and now - tr["ambig_ns"] <= hold
        st = "NEEDS_VERIFICATION" if (ambig or tr.get("dup_of")) else "STABLE"
        reason = ("ambiguous_association_with_close_target" if ambig else
                  ("possible_duplicate_of_existing_target" if tr.get("dup_of") else None))
        return {"status": st, "reason": reason, "ambiguous_events": tr["ambig_events"],
                "possible_duplicate_of": tr.get("dup_of"), "merged_ids": list(tr["merged_ids"]),
                "co_observed_with": sorted(tr["co_obs"])}

    def _content_repeat(self, now, out, T_odom_base, pose_info, info):
        """V6: ayni ham icerik, yeni (ileri) zaman damgasiyla geldi.
        * Robot (odometri) son benzersiz kareden beri durgunsa: kare DURAGANLIK kaniti olarak yaklasma penceresine
          eklenir; son benzersiz karede gozlenen hedefler bu karede 'tekrar' olarak gozlenmis sayilir. Yeni gozlem,
          Kalman guncellemesi veya dogrulama gozlemi DEGILDIR; pencere istatistiginde bagimsiz olcum sayilmaz.
        * Robot hareket ettiyse: sensor donmus (FROZEN_SENSOR) kabul edilir; pencereye 'donmus' kare eklenir, hedefler
          gozlenmemis sayilir ve bu kare pencerede kaldikca varis dogrulanmaz."""
        ac = self.cfg["approach"]
        self.duplicate_frames += 1
        info["duplicate_frame"], info["duplicate_reason"] = True, "same_sensor_content"
        moved = None
        if T_odom_base is not None and getattr(self, "last_unique_T", None) is not None:
            A, B = self.last_unique_T, T_odom_base
            dtr = float(np.linalg.norm(B[:2, 3] - A[:2, 3]))
            dyaw = abs(math.degrees(math.atan2(B[1, 0], B[0, 0]) - math.atan2(A[1, 0], A[0, 0])))
            dyaw = min(dyaw, 360.0 - dyaw)
            moved = bool(dtr > ac["stationary_max_translation_m"] or dyaw > ac["stationary_max_rotation_deg"])
        frozen = moved is not False                     # poz yoksa da kanit sayilmaz
        info["content_repeat"] = "FROZEN_SENSOR" if frozen else "STATIONARY_REPEAT"
        info["new_window_frame"] = True
        prev = self.window[-1]["targets"] if self.window else {}
        self.window.append({"ns": now, "T_odom_base": None if T_odom_base is None else T_odom_base.copy(),
                            "targets": {}, "repeat": not frozen, "frozen": frozen})
        self.last_stamp = now
        # V6.1 (Esra V5.2 duzeltmesi, VIEW03 teshisi): tekrarlanan icerik izin omrunu uzatmaz ve gorunur kacirma
        # saymaz; TTL son OZGUN gozlemden (last_ns) olculur. V6'da bu yolda TTL hic uygulanmiyordu (iz suresiz
        # LOST_TEMPORARY kaliyordu).
        ttl_ns = int(self.cfg["lifecycle"]["ttl_s"] * 1e9)
        for tr in self.tracks.values():
            tr["cur_obs"] = None
            if tr["expired_ns"] is None and now - tr["last_ns"] > ttl_ns:
                tr["expired_ns"], tr["expire_reason"] = now, "ttl_exceeded"
        T_oc = None if T_odom_base is None else T_odom_base @ self.T_base_cam
        targets, un, info = self._report(now, T_oc, [], info, pose_info, repeat_rows=None if frozen else prev)
        return targets, un, info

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
                    "plausible_for_human": ob.geom["plausible"],
                    "visible_area_m2": _num(ob.geom.get("visible_area_m2"), 3)},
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
        b = map_block(mc["map_frame_id"], now, T, p_odom, C_odom, mc["tf_sigma_xy_m"],
                      math.radians(mc["tf_sigma_yaw_deg"]), why)
        b.update(self._map_status(now))
        return b

    def _assoc_spread(self, tr):
        """V6: izin son gozlemlerinin (odom) ornek kovaryansi, gozlem kovaryanslarinin ortalamasini asiyorsa asan kisim
        (pozitif yari tanimli) raporlanan kovaryansa eklenir. Yanlis kazazede eslesmeleri bu sekilde belirsizlige girer."""
        zh = tr.get("z_hist") or []
        n_min = (self.cfg.get("identity") or {}).get("spread_min_observations", 4)
        if len(zh) < n_min:
            tr["assoc_spread_m"] = None
            return None
        Z = np.array([z for z, _ in zh])
        Rm = np.mean([R for _, R in zh], axis=0)
        C = np.cov(Z.T)
        w, V = np.linalg.eigh(C - Rm)
        E = (V * np.clip(w, 0.0, None)) @ V.T
        E[2, :] = E[:, 2] = 0.0                   # yalniz yatay
        tr["assoc_spread_m"] = float(np.sqrt(max(np.linalg.eigvalsh(E[:2, :2]).max(), 0.0)))
        return E

    def _map_status(self, now):
        """V6: harita konumunun guvenilirligi. MISSING: map->odom TF yok veya enterpolasyon araligi asildi; STALE: sensor
        damgasi en son map->odom orneginden max_tf_age_s'den fazla sonra (uc disi deger); UNVALIDATED: TF kaynagi (SLAM) dogrulanmadi (set_map_validation);
        VALID: TF var, guncel, dogrulanmis. reliable yalniz VALID iken true."""
        mc = self.cfg.get("map") or {}
        T, why = self._map_lookup(now)
        age = None
        if self.map_tf is not None and self.map_tf.t:
            # eskime: sensor damgasi en son map->odom orneginden SONRA ise aradaki sure (uc disi deger). Iki ornek
            # arasinda kalan damga enterpole edilir (aralik map.max_interpolation_gap_s ile sinirli) -> eski degil.
            age = max(0.0, (now - self.map_tf.t[-1]) / 1e9) if now >= self.map_tf.t[0] else (self.map_tf.t[0] - now) / 1e9
        val = getattr(self, "map_validated", (False, "not_validated"))
        if T is None:
            st = "MISSING"
        elif age is None or age > mc.get("max_tf_age_s", 0.2):
            st = "STALE"
        elif mc.get("require_validation", True) and not val[0]:
            st = "UNVALIDATED"
        else:
            st = "VALID"
        return {"map_status": st, "reliable": st == "VALID", "tf_age_s": _num(age, 3), "tf_lookup": why,
                "validation": {"validated": bool(val[0]), "reason": val[1]}}

    def _calibration(self, now):
        cam = self.cfg["camera"]
        _, why = self._map_lookup(now)
        _, pwhy = (None, "static_assumption") if self.pose_mode == "static_assumption" else self.poses.lookup(now)
        return {"camera_intrinsics_source": cam.get("source"), "intrinsics_fx_fy_cx_cy": cam["intrinsics_fx_fy_cx_cy"],
                "camera_extrinsics_base_from_camera_xyz_rpy": cam["base_from_camera_xyz_m"]
                + cam["base_from_camera_rpy_rad"],
                "odom_lookup_at_sensor_stamp": pwhy, "map_tf_lookup_at_sensor_stamp": why,
                "map_available": why in ("exact", "interpolated", "nearest_latest", "nearest_before_buffer"),
                **self._map_status(now),
                "registration_validated": False}

    def _base_block(self, stamp, p_b, C_b, sources, measured):
        d = pos_block(self.cfg["frames"]["base_frame_id"], stamp, p_b, C_b, sources, measured)
        r3, rh = self.loc.robot_center_distances(p_b)
        d["robot_center_distance_m"] = _num(r3, 3)
        d["robot_center_horizontal_distance_m"] = _num(rh, 3)
        return d

    def _report(self, now, T_odom_cam, untracked, info, pose_info, touched=(), repeat_rows=None):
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
            spread = self._assoc_spread(tr)
            if spread is not None:                   # V6: gozlemler beklenenden fazla sacilmissa (yanlis eslesme)
                P = P + spread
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
            if info.get("new_window_frame") and self.window and repeat_rows is not None:
                pr = repeat_rows.get(tr["id"])
                self.window[-1]["targets"][tr["id"]] = (dict(pr, repeat=True) if pr is not None else {
                    "exists": True, "lost": st in ("LOST_TEMPORARY", "EXPIRED"), "observed": False, "sensors": [],
                    "center_h": None, "center_sigma": None, "nearest_h": None, "nearest_sigma": None,
                    "extent": None, "repeat": True})
            elif info.get("new_window_frame") and self.window and self.window[-1].get("frozen"):
                self.window[-1]["targets"][tr["id"]] = {
                    "exists": True, "lost": st in ("LOST_TEMPORARY", "EXPIRED"), "observed": False, "sensors": [],
                    "center_h": None, "center_sigma": None, "nearest_h": None, "nearest_sigma": None,
                    "extent": None, "frozen": True}
            elif info.get("new_window_frame") and self.window:
                cm = cur.center_model if cur is not None else None
                cmh = None
                if cm is not None:
                    cbm, _ = self.loc.base_from_camera(cur.center_c, cur.cov_center_c)
                    cmh = float(math.hypot(cbm[0], cbm[1]))
                self.window[-1]["targets"][tr["id"]] = {
                    "center_h_meas": cmh, "center_sigma_radial": cm.get("sigma_radial_m") if cm else None,
                    "center_mode": (cm.get("mode") or cm.get("posture")) if cm else None, "repeat": False,
                    "src_ns": int(now) if cur is not None else None,
                    "exists": True, "lost": st in ("LOST_TEMPORARY", "EXPIRED"), "observed": cur is not None,
                    "sensors": list(cur.sources) if cur is not None else [],
                    "center_h": center_base["robot_center_horizontal_distance_m"] if (
                        center_base is not None and cur is not None) else None,
                    "center_sigma": c_sig, "nearest_h": near, "nearest_sigma": near_sig,
                    "extent": cur.geom["extent_max_m"] if (cur is not None and cur.geom is not None) else None}
            approach = self.appr.evaluate(self.window, tr["id"]) if self.window else None
            if approach is not None:
                # V6.1: suresi dolmus (EXPIRED) iz varis dogrulamasi veremez. V6'da durgun tekrarlar pencereyi
                # doldurdugunda TTL'den sonra bile ARRIVAL_VERIFIED kalabiliyordu. Yalniz daha siki; esik degismez.
                alive = tr["expired_ns"] is None
                approach["criteria"]["track_not_expired"] = alive
                if not alive and approach["status"] in ("ARRIVAL_VERIFIED", "IN_BAND_UNCERTAIN"):
                    approach["arrival_verified"] = False
                    approach["status"] = ("IN_BAND_CRITERIA_NOT_MET" if approach["criteria"].get("median_distance_in_band")
                                          else "NOT_IN_BAND_OR_INSUFFICIENT")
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
                                                            "static-target Kalman fusion in odom",
                                                  "center_estimation": self._center_estimation(tr, P, T_odom_cam)},
                             "measured_surface": {"odom": surface_odom, "camera": surface_cam, "base": surface_base}},
                "verification": {"status": ev, "confirmed": ok, "criteria": crit,
                                 "expire_reason": tr["expire_reason"]},
                "approach": approach,
                "identity": self._identity(tr, now),
                "report": None,
                "human_liveness": "NOT_VERIFIED",
                "semantic_confirmed": False,
                "registration_validated": False,
                "motion_authorized": False,
                "position_map_m": self._map_block(now, tr["x"], P),
                "position_world_m": None,
                "calibration": self._calibration(now),
                "size_check": {"status": size_status(tr, self.cfg.get("v5", {}), self.cfg.get("human_body_consistency")),
                               "full_view_observations": tr.get("full_view_n", 0),
                               "full_view_human_size_verified": size_status(
                                   tr, self.cfg.get("v5", {}), self.cfg.get("human_body_consistency")) == "HUMAN_SIZE_VERIFIED",
                               "consistent_full_views": tr.get("consistent_n", 0),
                               "max_full_view_extent_m": _num(tr.get("max_full_view_extent_m"), 3),
                               "min_required_m": self.cfg.get("v5", {}).get("min_full_view_extent_m")},
            }
            idn = target["identity"]
            ss = target["size_check"]["status"]
            reportable = bool(st == "MULTI_OBSERVATION_CONFIRMED" and idn["status"] == "STABLE"
                              and ss != "TOO_SMALL_FOR_HUMAN")
            why = [r for r, c in (("not_multi_observation_confirmed", st != "MULTI_OBSERVATION_CONFIRMED"),
                                  ("identity_needs_verification", idn["status"] != "STABLE"),
                                  ("too_small_for_human", ss == "TOO_SMALL_FOR_HUMAN")) if c]
            # V6 raporlama sozlesmesi: tuketici YALNIZ reportable=true hedefleri report_key ile raporlar. Birlesen
            # parcalar (merged_ids) ayni anahtari kullanir; olasi kopya (possible_duplicate_of) raporlanmaz.
            target["report"] = {"reportable": reportable, "report_key": tr["id"], "aliases": list(tr["merged_ids"]),
                                "not_reportable_reasons": why,
                                "class": "PERSON_CANDIDATE_LIVENESS_NOT_VERIFIED",
                                "note": "Mevcut sensorlerle canli insan / insan benzeri cansiz nesne (ornek: manken) "
                                        "ayrimi yapilamaz; hedef kesin canli insan olarak raporlanmaz."}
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
        self.obs_window = None
        self.last_observation_result = None

    def start_observation_window(self, stamp_ns, hint_xy_odom=None, hint_cov_xy=None, hint_xy_map=None,
                                 hint_source=None):
        """V7 aktif gozlem penceresi (active_observation.py): robot hedef yonune dondugunde cagrilir. Sonraki step()
        ciktilarinda out["active_observation"] alani pencere bitene kadar (bitis karesi dahil) doldurulur.
        hint_xy_map verilirse map -> odom TF'i (add_transform) ile odom'a cevrilir; TF yoksa ipucu kullanilmaz."""
        if hint_xy_map is not None and hint_xy_odom is None:
            T, _ = self.tracker._map_lookup(int(stamp_ns)) if hasattr(self.tracker, "_map_lookup") else (None, None)
            if T is not None:
                Ti = np.linalg.inv(T)
                hint_xy_odom = (Ti[:3, :3] @ np.array([hint_xy_map[0], hint_xy_map[1], 0.0]) + Ti[:3, 3])[:2]
                if hint_cov_xy is not None:
                    hint_cov_xy = Ti[:2, :2] @ np.asarray(hint_cov_xy, float)[:2, :2] @ Ti[:2, :2].T
        self.obs_window = ActiveObservationWindow(self.cfg.get("active_observation"))
        self.obs_window.start(stamp_ns, hint_xy_odom, hint_cov_xy, hint_source)
        return self.obs_window

    def add_odometry(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        return self.tracker.poses.add(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)

    def set_map_validation(self, validated, reason=""):
        """V6: map -> odom kaynaginin (SLAM) dogrulanmis olup olmadigi (ornek: ekibin SLAM baslatma kapisi gecti,
        lokalizasyon kalitesi kabul edildi). Dogrulanmamissa harita konumu 'reliable' isaretlenmez."""
        self.tracker.map_validated = (bool(validated), str(reason))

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
            "runtime_version": RUNTIME_VERSION,
            "pose_mode": self.pose_mode,
            "pose_status": "ok" if T is not None else "unavailable",
            "pose_lookup": pinfo,
            "pose_stamp_ns": int(stamp_ns),
            "odom_frame_id": fr["odom_frame_id"], "base_frame_id": fr["base_frame_id"],
            "camera_frame_id": fr["camera_frame_id"], "optical_frame_id": fr["optical_frame_id"],
            "duplicate_frame": info["duplicate_frame"], "duplicate_reason": info["duplicate_reason"],
            "content_repeat": info.get("content_repeat"),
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
        if self.obs_window is not None:                       # V7 aktif gozlem penceresi (yalniz pencere acikken)
            res = self.obs_window.update(out)
            out["active_observation"] = res
            if res is not None and res["window_complete"]:
                self.last_observation_result = res
                self.obs_window = None
        return out
