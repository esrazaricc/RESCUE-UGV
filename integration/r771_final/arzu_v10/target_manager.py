#!/usr/bin/env python3
"""V8 Target Manager + VictimRegistry (Esra 16.12.2026, maddeler 2, 3, 4, 6).

Algilama (V7 takipcisi: kara; AerialCascadeV6: hava) ciktisini kazazede kimligine baglar ve her kazazede icin
GUNCEL ve GECMIS dogrulamayi ayri tutar.

Ayrim (madde 2):
  historical_confirmation   kazazede bir zamanlar MULTI_OBSERVATION_CONFIRMED oldu (takipci birikimli olcutleri saglandi)
  seen_current_frame        bu karede islenen (gecerli) veride gorunuyor
  current_confirmation      SON `window_s` saniyede en az `min_independent` bagimsiz gozlem (farkli zaman damgasi ve
                            icerik hash'i, saglikli kare) VE bunlardan en az biri RGB+termal VE gecmis dogrulama var
  last_reliable_observation_ns  son bagimsiz gozlem zamani
GECMIS DOGRULAMA TEK BASINA YENI APPROACH/REPORT KARARINA YETMEZ; karar icin current_confirmation.confirmed gerekir.
Hareket yetkisi bu modulun isi degildir: motion_authorized her zaman false.

Kimlik (madde 3, 6): kalici victim_id (V001...). Bir kare icindeki iki ayri kara hedefi ASLA ayni kazazedeye baglanmaz
(bire bir atama) ve bir karede birlikte gorulen iki kazazede birbirine birlestirilemez (cannot-link).
Kayip: LOST kazazedenin konumu kesin hedef olarak sunulmaz (map_xy = null, son bilinen konum ayri alanda).

Durumlar (oncelik sirasi):
  REPORTED -> CONFIRMED(guncel) -> LOST -> REOBSERVATION_REQUIRED(gecmis dogrulama var, guncel yok)
  -> CURRENTLY_VISIBLE -> TRACKED(bellekte) -> HYPOTHESIS
"""
import collections
import math

import numpy as np

SCHEMA = "rescue_target_manager_v8"
STATES = ("HYPOTHESIS", "TRACKED", "CURRENTLY_VISIBLE", "CONFIRMED", "LOST", "REOBSERVATION_REQUIRED", "REPORTED")
DEFAULTS = {
    "window_s": 2.0,                    # V7 active_observation.window_s
    "min_independent": 2,               # V7 active_observation.min_independent_target_observations
    "min_rgb_thermal_in_window": 1,
    "visible_within_s": 0.5,            # CURRENTLY_VISIBLE: son gorulme en fazla ~2-5 kare once
    "track_hold_s": 6.0,               # gecici ortulmede hedef bellegi (V7 lifecycle: 6 gorunur kacirma ~4 s)
    "lost_after_s": 8.0,
    "position_inflate_m_per_s": 0.08,   # gorulmeyen hedefin konum belirsizligi buyumesi
    "gate_chi2": 5.991,                 # chi2(2 sd) %95
    "euclid_limit_m": 1.0,              # iki ayri kazazede merkezi arasi ~1 m (V7 identity.duplicate_m)
    "fuse_age_s": 5.0,
    "obs_history": 64,
}


def _cov2(c):
    c = np.asarray(c, float)
    return c[:2, :2].copy()


def _sigma_h(C):
    return float(math.sqrt(max(np.linalg.eigvalsh(C[:2, :2]).max(), 0.0)))


def _mahal(xy, C, xy2, C2):
    e = np.asarray(xy[:2]) - np.asarray(xy2[:2])
    try:
        return float(e @ np.linalg.solve(C[:2, :2] + C2[:2, :2], e)), float(np.linalg.norm(e))
    except np.linalg.LinAlgError:
        return float("inf"), float(np.linalg.norm(e))


def _fuse(a, b):
    (xa, Ca), (xb, Cb) = a, b
    S = Ca + Cb
    K = Ca @ np.linalg.inv(S)
    return xa + K @ (xb - xa), (np.eye(2) - K) @ Ca


class Victim:
    def __init__(self, vid, stamp_ns):
        self.id = vid
        self.first_ns = stamp_ns
        self.ground_keys, self.aerial_keys = set(), set()
        self.pos = {}                      # kaynak -> (xy, C, stamp_ns)
        self.obs = collections.deque(maxlen=DEFAULTS["obs_history"])   # (stamp, content_hash, hashes, rgb_thermal, src)
        self.last_obs_ns = None            # son bagimsiz gozlem
        self.last_seen_ns = None           # son gecerli karede gorulme
        self.hist_confirmed = False
        self.hist_first_ns = None
        self.hist_last_ns = None
        self.reported = False
        self.reported_ns = None
        self.support = {"aerial": {"rgb": False, "thermal": False, "depth": False, "last_ns": None},
                        "ground": {"rgb": False, "thermal": False, "depth": False, "last_ns": None}}
        self.det_conf = None
        self.vis_ratio = None
        self.partial = False
        self.alt_view = False
        self.occluded = False
        self.range_m = None
        self.assoc_conf = None
        self.assoc_status = None
        self.n_obs_total = 0
        # --- V9
        self.conf_score = None             # V6 takipci confidence_score (kara; kalibre olasilik degil)
        self.last_img = {}                 # kaynak -> {stamp_ns, bbox_uv, track_id, ...}: panel kirpintisi icin
        self.aerial_hist = []              # (stamp_ns, xy_map, C_map, conf, rgb_thermal, aerial_key) hava taramasi
        self.survey = None                 # AerialSurvey.finalize() sonucu (dondurulmus hava konumu)
        self.ground_track_ids = []         # bu kazazedeye bagli kara izleri (ilk gorulme sirasi)
        self.secondary_tracks = {}         # iz -> {"n": .., "max_dist_m": ..}: 1 m icinde ikinci iz olarak baglananlar
        self.multi_person = None           # V9.1: ayni karede >=2 ayri tespit bu kimlige baglandi (yakin kisiler)
        self.panel = {}                    # kaynak -> web paneli kirpintisi (web_panel.capture)

    @staticmethod
    def _obs_key(o):
        return (o[0], o[1], o[4])          # (damga, icerik hash'i, kaynak): ayni gozlem bir kez

    def merge_from(self, o):
        self.ground_keys |= o.ground_keys
        self.aerial_keys |= o.aerial_keys
        for s, v in o.pos.items():
            if s not in self.pos or v[2] > self.pos[s][2]:
                self.pos[s] = v
        # V9 duzeltmesi: V8 set(...) ile birlestiriyordu; gozlem demeti dict icerdigi icin TypeError veriyordu
        # (iki kazazede de gozlem tasiyorsa). V8 canli kayitlarinda bu yol hic calismadi (STEP_ERROR yok).
        uniq = {}
        for ob in list(self.obs) + list(o.obs):
            uniq.setdefault(self._obs_key(ob), ob)
        self.obs = collections.deque(sorted(uniq.values(), key=lambda x: x[0]), maxlen=DEFAULTS["obs_history"])
        self.aerial_hist = sorted(self.aerial_hist + o.aerial_hist, key=lambda r: r[0])
        for k, v in o.last_img.items():
            if k not in self.last_img or (v.get("stamp_ns") or 0) > (self.last_img[k].get("stamp_ns") or 0):
                self.last_img[k] = v
        for t in o.ground_track_ids:
            if t not in self.ground_track_ids:
                self.ground_track_ids.append(t)
        for t, s in o.secondary_tracks.items():
            self.secondary_tracks.setdefault(t, s)
        if getattr(o, "multi_person", None) and not getattr(self, "multi_person", None):
            self.multi_person = o.multi_person
        for k, v in o.panel.items():
            if k not in self.panel or (v.get("stamp_ns") or 0) > (self.panel[k].get("stamp_ns") or 0):
                self.panel[k] = v
        if self.survey is None:
            self.survey = o.survey
        if self.conf_score is None:
            self.conf_score = o.conf_score
        self.hist_confirmed |= o.hist_confirmed
        for a in ("hist_first_ns",):
            xs = [x for x in (self.hist_first_ns, o.hist_first_ns) if x is not None]
            self.hist_first_ns = min(xs) if xs else None
        xs = [x for x in (self.hist_last_ns, o.hist_last_ns) if x is not None]
        self.hist_last_ns = max(xs) if xs else None
        self.reported |= o.reported
        self.reported_ns = self.reported_ns or o.reported_ns
        for k in ("last_obs_ns", "last_seen_ns"):
            xs = [x for x in (getattr(self, k), getattr(o, k)) if x is not None]
            setattr(self, k, max(xs) if xs else None)
        for src in self.support:
            for s in ("rgb", "thermal", "depth"):
                self.support[src][s] |= o.support[src][s]
            xs = [x for x in (self.support[src]["last_ns"], o.support[src]["last_ns"]) if x is not None]
            self.support[src]["last_ns"] = max(xs) if xs else None
        self.n_obs_total += o.n_obs_total

    def position(self, stamp_ns, fuse_age_s):
        """Birlesik konum: taze kaynaklar kovaryans agirlikli birlestirilir; hepsi eskiyse en yenisi."""
        if not self.pos:
            return None, None, None
        fresh = [(x, C) for (x, C, ns) in self.pos.values() if (stamp_ns - ns) / 1e9 <= fuse_age_s]
        latest_ns = max(ns for (_, _, ns) in self.pos.values())
        if not fresh:
            x, C, _ = max(self.pos.values(), key=lambda v: v[2])
            return x, C, latest_ns
        x, C = fresh[0]
        for f in fresh[1:]:
            x, C = _fuse((x, C), f)
        return x, C, latest_ns


class TargetManager:
    def __init__(self, cfg=None, world_map=None, matcher=None):
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.world_map = world_map
        self.victims = []
        self.next = 1
        self.cannot_link = set()
        self.co_count = {}
        self.reported_log = []
        self.events = []
        if matcher is None:
            from aerial_ground_matching import AerialGroundMatcher
            matcher = AerialGroundMatcher({"require_confirmed": False})
        self.matcher = matcher
        self.last_aerial_match = []

    # ---------------------------------------------------------------- yardimcilar
    def _new(self, stamp_ns):
        v = Victim(f"V{self.next:03d}", stamp_ns)
        self.next += 1
        self.victims.append(v)
        return v

    def _by_id(self, vid):
        return next((v for v in self.victims if v.id == vid), None)

    def _can_merge(self, a, b):
        return frozenset((a.id, b.id)) not in self.cannot_link

    def _merge(self, keep, drop, why):
        if keep is drop:
            return keep
        if not self._can_merge(keep, drop):
            self.events.append({"event": "MERGE_REFUSED_CANNOT_LINK", "a": keep.id, "b": drop.id})
            return keep
        if drop.first_ns is not None and (keep.first_ns is None or drop.first_ns < keep.first_ns):
            keep, drop = drop, keep               # daha eski kimlik korunur
        keep.merge_from(drop)
        self.victims.remove(drop)
        self.cannot_link = {frozenset(keep.id if x == drop.id else x for x in p) for p in self.cannot_link}
        self.events.append({"event": "MERGED", "kept": keep.id, "dropped": drop.id, "why": why})
        return keep

    @staticmethod
    def _ground_keys(t):
        rep = t.get("report") or {}
        ident = t.get("identity") or {}
        ks = {t.get("target_id"), rep.get("report_key")} | set(rep.get("aliases") or []) | set(ident.get("merged_ids") or [])
        return {k for k in ks if k}

    @staticmethod
    def _ground_pos(t):
        pm = t.get("position_map_m")
        if not pm or pm.get("xyz_m") is None or pm.get("map_status") not in (None, "VALID"):
            return None, None
        return np.asarray(pm["xyz_m"][:2], float), _cov2(pm["covariance_m2"])

    def _aerial_pos(self, cand):
        """Hava adayi konumu: AerialCascade 'world' (Gazebo TF) cercevesinde verir; map'e WorldMapTransform ile cevrilir.
        Donusum yoksa None (hava adayi eslestirilemez, uyari uretilir)."""
        pm = cand.get("position_map_m")
        if not pm or pm.get("xyz_m") is None:
            return None, None
        if self.world_map is None or not self.world_map.available:
            return None, None
        return self.world_map.world_to_map(pm["xyz_m"][:2], _cov2(pm["covariance_m2"]))

    def _record_obs(self, v, guard, src, rgb_thermal, stamp_ns, sensors):
        v.last_seen_ns = stamp_ns
        v.support[src]["last_ns"] = stamp_ns
        for s in sensors:
            if s in v.support[src]:
                v.support[src][s] = True
        if guard.get("independent"):
            if not v.obs or v.obs[-1][0] != stamp_ns:
                # V9: 6. alan = bu gozlemde kullanilan sensorler (varis dogrulamasi RGB+termal+derinlik ister)
                v.obs.append((stamp_ns, guard["content_hash"], dict(guard["sensor_hashes"]), bool(rgb_thermal), src,
                              tuple(sorted(s for s in sensors if s in ("rgb", "thermal", "depth")))))
                v.n_obs_total += 1
            v.last_obs_ns = stamp_ns

    # ---------------------------------------------------------------- kara
    def update_ground(self, out, guard, stamp_ns=None):
        stamp_ns = int(out["stamp_ns"] if stamp_ns is None else stamp_ns)
        if not guard.get("process", True):
            return
        targets = [t for t in out.get("targets", []) if t.get("state") != "EXPIRED"
                   and not (t.get("identity") or {}).get("possible_duplicate_of")]
        assign = {}
        for i, t in enumerate(targets):
            hits = [v for v in self.victims if self._ground_keys(t) & v.ground_keys]
            if hits:
                v = hits[0]
                for o in hits[1:]:
                    v = self._merge(v, o, "ground_identity")
                assign[i] = v
        # Ayni kare icinde bir kazazedeye yalniz bir hedef: cakisirsa en yakin konumlu kalir, digeri yeni/aday olur
        used = {}
        for i, v in list(assign.items()):
            if v.id in used:
                j = used[v.id]
                pi, Ci = self._ground_pos(targets[i])
                pj, Cj = self._ground_pos(targets[j])
                vp, vC, _ = v.position(stamp_ns, self.c["fuse_age_s"])
                di = _mahal(pi, Ci, vp, vC)[0] if (pi is not None and vp is not None) else math.inf
                dj = _mahal(pj, Cj, vp, vC)[0] if (pj is not None and vp is not None) else math.inf
                loser = i if di > dj else j
                del assign[loser]
                if loser == j:
                    used[v.id] = i
            else:
                used[v.id] = i
        # Kimliksiz hedefler: konum kapisiyla bire bir atama, kapi disindakiler yeni kazazede
        free = [i for i in range(len(targets)) if i not in assign]
        cand_v = [v for v in self.victims if v.id not in used and v.pos]
        if free and cand_v:
            cost = np.full((len(free), len(cand_v)), 1e9)
            for a, i in enumerate(free):
                p, C = self._ground_pos(targets[i])
                if p is None:
                    continue
                for b, v in enumerate(cand_v):
                    vp, vC, _ = v.position(stamp_ns, self.c["fuse_age_s"])
                    d2, eu = _mahal(p, C, vp, vC)
                    if d2 <= self.c["gate_chi2"] and eu <= self.c["euclid_limit_m"] and \
                            all(frozenset((v.id, w.id)) not in self.cannot_link for w in assign.values()):
                        cost[a, b] = d2
            from perception_runtime import linear_sum_assignment
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] < 1e9:
                    assign[free[a]] = cand_v[b]
        # Kimliksiz ve kapi disinda kalan hedef: baska bir kazazedenin duplicate_m (1 m) icindeyse ayni kisinin ikinci izi
        # sayilir (V7: iki ayri kazazede merkezi en az ~1 m); yoksa yeni kazazede. Ikincil iz konum guncellemez.
        secondary = set()
        for i, t in enumerate(targets):
            if assign.get(i) is not None:
                continue
            p, _ = self._ground_pos(t)
            near = None
            if p is not None:
                for v in self.victims:
                    vp, _, vns = v.position(stamp_ns, self.c["fuse_age_s"]) if v.pos else (None, None, None)
                    if vp is not None and (stamp_ns - vns) / 1e9 <= self.c["fuse_age_s"] and \
                            float(np.linalg.norm(p - vp)) < self.c["euclid_limit_m"] and \
                            all(frozenset((v.id, w.id)) not in self.cannot_link for w in assign.values()):
                        if near is None or float(np.linalg.norm(p - vp)) < near[1]:
                            near = (v, float(np.linalg.norm(p - vp)))
            if near is not None:
                assign[i] = near[0]
                secondary.add(i)
                self.events.append({"event": "SECONDARY_TRACK_WITHIN_DUPLICATE_M", "victim": near[0].id,
                                    "track": t.get("target_id"), "dist_m": round(near[1], 3), "stamp_ns": stamp_ns})
            else:
                assign[i] = self._new(stamp_ns)
        seen_ids = []
        for i, t in enumerate(targets):
            v = assign[i]
            v.ground_keys |= self._ground_keys(t)
            p, C = self._ground_pos(t)
            observed = bool(t.get("observed_this_frame"))
            if i in secondary:
                p = None
            if p is not None and observed:
                v.pos["ground"] = (p, C, stamp_ns)
            elif p is not None and "ground" not in v.pos:
                v.pos["ground"] = (p, C, stamp_ns)
            img = t.get("image") or {}
            if observed:
                seen_ids.append(v.id)
                rgbth = img.get("rgb_status") == "RGB_THERMAL_CANDIDATE" or (
                    "rgb" in (img.get("sensors") or []) and img.get("thermal_support"))
                sens = list(img.get("sensors") or [])
                if img.get("thermal_support") and "thermal" not in sens:
                    sens.append("thermal")
                self._record_obs(v, guard, "ground", rgbth, stamp_ns, sens)
                # --- V9: panel kirpintisi, iz kimligi, guven skoru
                tid = t.get("target_id")
                if tid and tid not in v.ground_track_ids:
                    v.ground_track_ids.append(tid)
                if i in secondary and tid:
                    s = v.secondary_tracks.setdefault(tid, {"n": 0, "max_dist_m": 0.0})
                    s["n"] += 1
                    pp, _ = self._ground_pos(t)
                    vp = v.pos.get("ground")
                    if pp is not None and vp is not None:
                        s["max_dist_m"] = round(max(s["max_dist_m"], float(np.linalg.norm(pp - vp[0]))), 3)
                if img.get("bbox_uv") is not None and (i not in secondary or "ground" not in v.last_img):
                    v.last_img["ground"] = {"stamp_ns": int(stamp_ns), "bbox_uv": list(img["bbox_uv"]),
                                            "track_id": tid, "sensors": sens, "secondary": i in secondary}
                if t.get("confidence_score") is not None and i not in secondary:
                    v.conf_score = t.get("confidence_score")
                v.det_conf = (t.get("rgb") or {}).get("last_confidence", v.det_conf)
                v.range_m = (t.get("distance") or {}).get("range_to_center_m", v.range_m)
                vis = t.get("visibility") or {}
                v.occluded = bool(vis.get("occlusion_suspected") or vis.get("status") in ("PARTIAL", "OCCLUDED"))
                ce = ((t.get("position") or {}).get("estimated_center") or {}).get("center_estimation") or {}
                v.vis_ratio = ce.get("visible_body_ratio", v.vis_ratio)
                v.partial = bool(ce.get("partial_view"))
                v.alt_view = bool((ce.get("alternative_view") or {}).get("required"))
            if (t.get("verification") or {}).get("confirmed") or t.get("evidence_level") == "MULTI_OBSERVATION_CONFIRMED":
                if guard.get("independent") or v.hist_confirmed:
                    if not v.hist_confirmed:
                        v.hist_first_ns = stamp_ns
                    v.hist_confirmed = True
                    v.hist_last_ns = stamp_ns
        # Birlikte gorulen farkli kazazedeler birlestirilemez
        ids = sorted(set(seen_ids))
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                va, vb = self._by_id(ids[a]), self._by_id(ids[b])
                pa, pb = va.pos.get("ground"), vb.pos.get("ground")
                if pa is None or pb is None or float(np.linalg.norm(pa[0] - pb[0])) < self.c["euclid_limit_m"]:
                    continue                        # 1 m'den yakin iki iz ayni kisi olabilir: ayri kisi kaniti degil
                key = frozenset((ids[a], ids[b]))
                self.co_count[key] = self.co_count.get(key, 0) + 1
                if self.co_count[key] >= 2:         # en az 2 karede, >= 1 m arayla birlikte gorulduler
                    self.cannot_link.add(key)
        # V9: yalniz-kara kazazedesinin bu karedeki konumu TEK bir hava taramasi kaydinin kapisindaysa
        # (d2 <= gate_chi2 ve <= euclid_limit_m) ikisi ayni kisidir: birlestirilir (eski kimlik kalir). Hava kaydi bu
        # karede baska bir kara iziyle gorulmemis olmalidir (ayni karede ikisi gorulduyse iki ayri iz; o durum ikincil iz
        # / cannot_link kurallarina kalir). Neden: kara izi ilk karede gecerli map konumu olmadan acilirsa yeni kimlik
        # alir ve iz anahtari onu tasir (D2 canli kosulari: hava V003 / kara V005 0.22 m; hava V001 / kara V006).
        # Kapida birden fazla hava kaydi varsa birlestirilmez.
        seen_set = set(seen_ids)
        for vid in sorted(seen_set):
            v = self._by_id(vid)
            if v is None or v.aerial_keys or "ground" not in v.pos or v.pos["ground"][2] != stamp_ns:
                continue
            gp, gC, _ = v.pos["ground"]
            hits = []
            for u in self.victims:
                if u is v or not u.aerial_keys or u.id in seen_set or "aerial" not in u.pos:
                    continue
                d2, eu = _mahal(gp, gC, u.pos["aerial"][0], u.pos["aerial"][1])
                if d2 <= self.c["gate_chi2"] and eu <= self.c["euclid_limit_m"]:
                    hits.append((d2, u))
            if len(hits) == 1:
                self._merge(hits[0][1], v, "ground_in_aerial_survey_gate")
            elif len(hits) > 1:
                self.events.append({"event": "GROUND_AERIAL_LINK_AMBIGUOUS", "victim": v.id,
                                    "candidates": [u.id for _, u in hits], "stamp_ns": stamp_ns})

    # ---------------------------------------------------------------- hava
    def update_aerial(self, aerial_out, guard, ground_targets=None, stamp_ns=None):
        """Hava adaylarini kara hedefleriyle V7 AerialGroundMatcher ile eslestirir, kazazede kayitlarina baglar."""
        stamp_ns = int(aerial_out["stamp_ns"] if stamp_ns is None else stamp_ns)
        self.last_aerial_match = []
        if not guard.get("process", True):
            return []
        warns = []
        cands = []
        for a in aerial_out.get("candidates", []):
            if not (a.get("cascade") or {}).get("consumable"):
                continue
            p, C = self._aerial_pos(a)
            if p is None:
                warns.append("WORLD_MAP_TRANSFORM_UNAVAILABLE")
                continue
            b = dict(a)
            pm = dict(a["position_map_m"])
            pm.update(frame_id="map", xyz_m=[float(p[0]), float(p[1]), float(pm["xyz_m"][2])],
                      covariance_m2=[[float(C[0, 0]), float(C[0, 1]), 0.0], [float(C[1, 0]), float(C[1, 1]), 0.0],
                                     [0.0, 0.0, float((pm.get("covariance_m2") or [[0], [0], [0, 0, 0.01]])[2][2])]])
            b["position_map_m"] = pm
            cands.append(b)
        gts = [t for t in (ground_targets or []) if t.get("state") != "EXPIRED"]
        res = self.matcher.match(cands, gts, stamp_ns)["matches"] if cands else []
        self.last_aerial_match = res
        by_key = {r["aerial_key"]: r for r in res}
        frame_assign = {}                 # V9.1: bu karede kazazede -> hava adaylari
        for a in cands:
            cas = a["cascade"]
            ak = f"A{cas['cache_id']}"
            p, C = self._cov_pos(a)
            r = by_key.get(ak, {})
            vic = next((v for v in self.victims if ak in v.aerial_keys), None)
            st = r.get("status")
            if st in ("REACQUIRED_CONFIRMED", "REACQUIRED_UNCONFIRMED") and r.get("ground_report_key"):
                gv = next((v for v in self.victims if r["ground_report_key"] in v.ground_keys or
                           r.get("ground_target_id") in v.ground_keys), None)
                if gv is not None:
                    vic = gv if vic is None else self._merge(gv, vic, "aerial_ground_match")
                    d2 = r.get("mahalanobis_d2")
                    vic.assoc_conf = None if d2 is None else round(math.exp(-0.5 * float(d2)), 3)
                    vic.assoc_status = st
            elif st in ("AMBIGUOUS", "IDENTITY_CONFLICT"):
                if vic is None:
                    vic = self._new(stamp_ns)
                vic.assoc_status, vic.assoc_conf = st, 0.0
            if vic is None:       # konumla mevcut hava kaydi (farkli cache_id) ara
                # V9: kara izi artik yasamayan (EXPIRED) yalniz-kara kazazedesi de aday: once kara robotunun uzaktan
                # gordugu kisi, hava taramasinda ayni kapida (d2 <= gate_chi2, <= euclid_limit_m) gorulurse ayni kimlik
                # kalir (D2 canli kosusunda V001/V004 cift kimligi). Aktif kara izi olanlar eslestiriciye birakilir.
                live_g = set().union(*[self._ground_keys(t) for t in gts]) if gts else set()
                best = None
                for v in self.victims:
                    if ("aerial" in v.pos and not v.ground_keys) or \
                            (v.ground_keys and not v.aerial_keys and not (v.ground_keys & live_g)):
                        vp, vC, _ = v.position(stamp_ns, self.c["fuse_age_s"])
                        d2, eu = _mahal(p, C, vp, vC)
                        if d2 <= self.c["gate_chi2"] and eu <= self.c["euclid_limit_m"] and (best is None or eu < best[1]):
                            best = (v, eu)
                vic = best[0] if best else self._new(stamp_ns)
            vic.aerial_keys.add(ak)
            frame_assign.setdefault(id(vic), (vic, set()))[1].add(ak)
            vic.pos["aerial"] = (p, C, stamp_ns)
            rgbth = bool(a.get("thermal_support")) and a.get("confidence") is not None
            self._record_obs(vic, guard, "aerial", rgbth, stamp_ns,
                             ["rgb"] + (["thermal"] if a.get("thermal_support") else []) +
                             # V9 duzeltmesi: hava adayinda alan adi 'depth_valid' (V8 olmayan anahtarlari okuyordu,
                             # hava derinlik destegi hic isaretlenmiyordu)
                             (["depth"] if a.get("depth_valid", a.get("depth_support", a.get("depth_ok"))) else []))
            vic.det_conf = a.get("confidence", vic.det_conf)
            if vic.assoc_conf is None:
                vic.assoc_conf = 1.0
            # --- V9: hava taramasi gecmisi ve panel kirpintisi
            if guard.get("independent"):
                vic.aerial_hist.append((int(stamp_ns), np.asarray(p, float).copy(), np.asarray(C, float).copy(),
                                        a.get("confidence"), rgbth, ak))
            bb = a.get("bbox_xyxy") or a.get("bbox")
            if bb is not None:
                vic.last_img["aerial"] = {"stamp_ns": int(stamp_ns), "bbox_uv": [int(round(float(x))) for x in bb],
                                          "track_id": ak, "sensors": ["rgb"] + (["thermal"] if a.get("thermal_support") else []),
                                          "secondary": False,
                                          "thermal_bbox_uv": (a.get("evidence") or {}).get("thermal_bbox_xyxy")}
        # V9.1: ayni hava karesinde iki ayri aday ayni kimlige baglandiysa (yakin iki kisi) kalici kanit;
        # arrival_verifier bu kimligi dogrulamaz (AMBIGUOUS).
        for vic, keys in frame_assign.values():
            if len(keys) >= 2 and vic in self.victims:
                vic.multi_person = {"stamp_ns": int(stamp_ns), "aerial_keys": sorted(keys),
                                    "source": "aerial_same_frame"}
        return warns

    @staticmethod
    def _cov_pos(a):
        pm = a["position_map_m"]
        return np.asarray(pm["xyz_m"][:2], float), _cov2(pm["covariance_m2"])

    # ---------------------------------------------------------------- rapor / durum
    def mark_reported(self, victim_id, stamp_ns):
        """Gorev yoneticisi bir kazazedeyi raporladiginda cagrilir; kimlik korunur, yeniden gorulunce yeni kazazede olmaz."""
        v = self._by_id(victim_id)
        if v is None:
            return False
        v.reported, v.reported_ns = True, int(stamp_ns)
        self.reported_log.append({"victim_id": victim_id, "stamp_ns": int(stamp_ns)})
        return True

    def _window(self, v, stamp_ns):
        lo = stamp_ns - int(self.c["window_s"] * 1e9)
        w = [o for o in v.obs if lo <= o[0] <= stamp_ns]
        uniq = {}
        for o in w:
            uniq.setdefault(o[1], o)            # ayni icerik hash'i tek gozlem
        return list(uniq.values())

    def status_of(self, v, stamp_ns):
        w = self._window(v, stamp_ns)
        n_rgbth = sum(1 for o in w if o[3])
        cur = bool(v.hist_confirmed and len(w) >= self.c["min_independent"]
                   and n_rgbth >= self.c["min_rgb_thermal_in_window"])
        age = None if v.last_seen_ns is None else (stamp_ns - v.last_seen_ns) / 1e9
        if v.reported:
            st = "REPORTED"
        elif cur:
            st = "CONFIRMED"
        elif age is not None and age > self.c["lost_after_s"]:
            st = "LOST"
        elif v.hist_confirmed:
            st = "REOBSERVATION_REQUIRED"
        elif age is not None and age <= self.c["visible_within_s"]:
            st = "CURRENTLY_VISIBLE"
        elif age is not None and age <= self.c["track_hold_s"] and v.n_obs_total >= 2:
            st = "TRACKED"
        elif age is not None and age <= self.c["lost_after_s"]:
            st = "HYPOTHESIS"
        else:
            st = "LOST"
        return st, cur, w, n_rgbth, age

    def snapshot(self, stamp_ns, ground_view=None, advisor=None):
        """Kazazede basina V8 JSON kaydi (vla_interface.py bicime donusturur)."""
        out = []
        stamp_ns = int(stamp_ns)
        for v in sorted(self.victims, key=lambda x: x.id):
            st, cur, w, n_rgbth, age = self.status_of(v, stamp_ns)
            p, C, pos_ns = v.position(stamp_ns, self.c["fuse_age_s"])
            observed_now = bool(v.last_seen_ns is not None and v.last_seen_ns == stamp_ns)
            if p is None or st == "LOST":
                pos_status = "NONE" if p is None else "LAST_KNOWN_UNVERIFIED"
            elif age is not None and age <= self.c["visible_within_s"]:
                pos_status = "OBSERVED"
            else:
                pos_status = "REMEMBERED"
            sig = None
            if p is not None:
                extra = 0.0 if pos_status == "OBSERVED" else self.c["position_inflate_m_per_s"] * max(
                    (stamp_ns - pos_ns) / 1e9, 0.0)
                sig = round(math.sqrt(_sigma_h(C) ** 2 + extra ** 2), 3)
            show = pos_status in ("OBSERVED", "REMEMBERED")
            rec = {"victim": v, "status": st, "current": cur, "window": w, "n_rgbth": n_rgbth, "age_s": age,
                   "seen_current_frame": observed_now,
                   "map_xy": None if not show else [round(float(p[0]), 3), round(float(p[1]), 3)],
                   "last_known_map_xy": None if (p is None or show) else [round(float(p[0]), 3), round(float(p[1]), 3)],
                   "position_status": pos_status, "position_uncertainty_m": sig,
                   "in_ground_view": None if (ground_view is None or p is None) else ground_view(p)}
            if advisor is not None:
                rec["recommendation"] = advisor(rec, self)
            out.append(rec)
        return out

    def summary(self):
        return {"victims": len(self.victims), "reported": [r["victim_id"] for r in self.reported_log],
                "cannot_link_pairs": sorted(sorted(p) for p in self.cannot_link), "events": list(self.events)}
