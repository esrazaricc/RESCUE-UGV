#!/usr/bin/env python3
"""V7 hava-kara hedef eslestirmesi (Esra 16.12.2026 istegi, madde 4).

Havadan gelen kazazede adayinin (AerialCascadeV6 ciktisi, map cercevesi) kara kamerasinda yeniden bulundugunu
dogrular ve ayni kisinin iki kez sayilmasini engeller. Kontroller (her biri ciktida ayri):
  location_uncertainty : Mahalanobis d2 = e^T (C_hava + C_kara + C_ek)^-1 e <= chi2(2 sd) %95 (5.991)
  spatial_consistency  : yatay Oklid mesafe <= euclid_limit_m (1.0 m = identity.duplicate_m; iki ayri kazazede merkezi
                         arasi en az ~1 m) VE ayni hava adayinin (cache_id) onceki konumlari da bu sinirda
  target_identity      : kara hedefi kimligi STABLE, olasi kopya degil; hava adayi <-> kara hedefi bire bir atama
                         (Hungarian, d2 maliyeti); onceki eslesmeyle celisme yok (kayit defteri)
  thermal_support      : hava adayi insan bandinda termal destekli VE kara hedefinde en az bir termal gozlem
  depth_consistency    : kara hedefi derinlikle konumlanmis ve boyutu insan icin kucuk degil; hava adayinin derinlik
                         (yukseklik/alan) denetimi gecti; iki yukseklik (z) 3 sigma icinde
Durumlar (hava adayi basina):
  REACQUIRED_CONFIRMED   tum kontroller gecti ve kara hedefi MULTI_OBSERVATION_CONFIRMED + raporlanabilir
  REACQUIRED_UNCONFIRMED konum + mekansal + kimlik gecti; termal/derinlik/kara dogrulamasi eksik -> yeniden gozlem
  AMBIGUOUS              birden fazla kara hedefi kapida -> yeniden gozlem
  IDENTITY_CONFLICT      hava adayi daha once baska bir kara hedefiyle eslesmisti -> yeniden gozlem
  NOT_REACQUIRED         aday kara kamerasinin gorus alaninda/menzilinde goruldu ama kapida kara hedefi yok
  NOT_IN_GROUND_VIEW     aday henuz kara kamerasinin gorus alanina/menziline girmedi (karar verilemez)
Kopya onleme (VictimRegistry): her kazazede bir victim_key alir; hava cache_id'leri ve kara report_key/aliases ayni
anahtara baglanir. Yeni gelen aday ya da hedef, kayitli bir kazazedeyle ayni kimligi tasiyorsa ya da kapisi ve
Oklid siniri icindeyse ayni kisi sayilir. unique_victims = kayit defterindeki anahtar sayisi.
Gercek kazazede konumlari bu modulun girdisi degildir. Hareket komutu uretmez (motion_authorized her zaman false).

  m = AerialGroundMatcher()
  res = m.match(aerial_out["candidates"], ground_out["targets"], stamp_ns, T_map_odom=(x, y, yaw),
                ground_view=lambda xy_map: ...)   # istege bagli: noktanin kara kamerasinda gorulebilirligi
"""
import math

import numpy as np

SCHEMA = "rescue_aerial_ground_match_v7"
DEFAULTS = {"gate_chi2": 5.991, "euclid_limit_m": 1.0, "z_sigma_k": 3.0, "require_consumable": True,
            "require_confirmed": True, "registry_merge_m": 1.0, "ground_frame_z_offset_m": 0.21}
# ground_frame_z_offset_m: kara odom cercevesi sasi yuksekliginde (odometri z = 0, sasi zeminden 0.21 m;
# tracking_config observation.base_height_above_ground_m). 2B SLAM map -> odom TF'i z vermez; hava konumu ise zemin
# z = 0 olan map'tedir. Yalniz yukseklik (z) karsilastirmasinda kara z'sine eklenir.


def _blk(b):
    if not b or b.get("xyz_m") is None or b.get("covariance_m2") is None:
        return None, None
    p = np.asarray(b["xyz_m"], float)
    C = np.asarray(b["covariance_m2"], float)
    if p.shape[0] < 2 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(C)):
        return None, None
    return p, C


def ground_xyz_cov_map(t, T_map_odom=None):
    """Kara hedefinin map konumu (xyz, 3x3). T_map_odom=(x, y, yaw) verilirse odom tahmini donusturulur."""
    if T_map_odom is not None:
        p, C = _blk(((t.get("position") or {}).get("estimated_center") or {}).get("odom"))
        if p is None:
            return None, None, "no_odom_estimate"
        x, y, yaw = T_map_odom
        R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        return R @ p + np.array([x, y, 0.0]), R @ C @ R.T, "odom+T_map_odom"
    p, C = _blk(t.get("position_map_m"))
    return (p, C, "position_map_m") if p is not None else (None, None, "no_map_position")


def _assign(cost):
    """Kucuk Hungarian (scipy'siz): perception_runtime.linear_sum_assignment ile ayni arayuz."""
    import perception_runtime as prt
    return prt.linear_sum_assignment(cost)


class VictimRegistry:
    """Kazazede kayit defteri: ayni kisi hava ve karada tek victim_key ile sayilir."""

    def __init__(self, merge_m=1.0, gate_chi2=5.991):
        self.items, self.next = [], 1
        self.merge_m, self.gate = merge_m, gate_chi2

    def _near(self, xy, C):
        best, bd = None, None
        for it in self.items:
            e = np.asarray(xy[:2]) - it["xy"]
            eu = float(np.linalg.norm(e))
            try:
                d2 = float(e @ np.linalg.solve(np.asarray(C)[:2, :2] + it["C"], e))
            except np.linalg.LinAlgError:
                continue
            if eu <= self.merge_m and d2 <= self.gate and (bd is None or eu < bd):
                best, bd = it, eu
        return best

    def resolve(self, xy, C, aerial_ids=(), ground_keys=(), stamp_ns=None):
        """Kimlik (cache_id / report_key) ya da konumla eslesen kaydi bulur veya yeni kayit acar.
        Donus: (kayit, yeni_mi, ayni kisiye bagli birden fazla kayit birlesti mi)."""
        hits = [it for it in self.items if (set(aerial_ids) & it["aerial"]) or (set(ground_keys) & it["ground"])]
        if not hits:
            n = self._near(xy, C)
            hits = [n] if n is not None else []
        merged = False
        if not hits:
            it = {"victim_key": f"V{self.next:03d}", "xy": np.asarray(xy[:2], float), "C": np.asarray(C)[:2, :2].copy(),
                  "aerial": set(), "ground": set(), "first_ns": stamp_ns, "last_ns": stamp_ns}
            self.next += 1
            self.items.append(it)
            new = True
        else:
            it, new = hits[0], False
            for o in hits[1:]:                    # iki kayit ayni kisiye ait cikti -> birlestir (kopya sayilmaz)
                it["aerial"] |= o["aerial"]
                it["ground"] |= o["ground"]
                self.items.remove(o)
                merged = True
            # bilgi fuzyonu (kovaryans agirlikli)
            S = it["C"] + np.asarray(C)[:2, :2]
            K = it["C"] @ np.linalg.inv(S)
            it["xy"] = it["xy"] + K @ (np.asarray(xy[:2]) - it["xy"])
            it["C"] = (np.eye(2) - K) @ it["C"]
            it["last_ns"] = stamp_ns
        it["aerial"] |= set(aerial_ids)
        it["ground"] |= set(ground_keys)
        return it, new, merged

    def summary(self):
        return [{"victim_key": it["victim_key"], "xy_m": [round(float(v), 3) for v in it["xy"]],
                 "aerial_cache_ids": sorted(it["aerial"]), "ground_report_keys": sorted(it["ground"])}
                for it in self.items]


class AerialGroundMatcher:
    def __init__(self, cfg=None):
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.registry = VictimRegistry(self.c["registry_merge_m"], self.c["gate_chi2"])
        self.aerial_hist = {}          # cache_id -> [xy, ...]
        self.bind = {}                 # cache_id -> ground report_key (ilk eslesme)

    def _aerial_list(self, aerial_cands):
        out = []
        for a in aerial_cands:
            cas = a.get("cascade") or {}
            if self.c["require_consumable"] and not cas.get("consumable"):
                continue
            p, C = _blk(a.get("position_map_m"))
            if p is None:
                continue
            cid = cas.get("cache_id")
            key = f"A{cid}" if cid is not None else a.get("candidate_id")
            if cid is not None:
                self.aerial_hist.setdefault(key, []).append(p[:2].copy())
                del self.aerial_hist[key][:-20]
            out.append((a, key, p, C))
        return out

    def match(self, aerial_cands, ground_targets, stamp_ns, T_map_odom=None, extra_cov_xy=None, ground_view=None):
        g = self.c
        A = self._aerial_list(aerial_cands)
        G = []
        for t in ground_targets:
            if t.get("state") == "EXPIRED":
                continue
            if (t.get("identity") or {}).get("possible_duplicate_of"):
                continue
            p, C, src = ground_xyz_cov_map(t, T_map_odom)
            if p is None:
                continue
            rep = t.get("report") or {}
            G.append((t, rep.get("report_key") or t["target_id"], list(rep.get("aliases") or []), p, C, src))
        extra = np.zeros((2, 2)) if extra_cov_xy is None else np.asarray(extra_cov_xy, float)[:2, :2]
        D2 = np.full((len(A), len(G)), np.inf)
        EU = np.full((len(A), len(G)), np.inf)
        for i, (a, ak, pa, Ca) in enumerate(A):
            for j, (t, gk, al, pg, Cg, src) in enumerate(G):
                e = pa[:2] - pg[:2]
                S = Ca[:2, :2] + Cg[:2, :2] + extra
                try:
                    D2[i, j] = float(e @ np.linalg.solve(S, e))
                except np.linalg.LinAlgError:
                    continue
                EU[i, j] = float(np.linalg.norm(e))
        BIG = 1e9
        cost = np.where((D2 <= g["gate_chi2"]) & (EU <= g["euclid_limit_m"]), D2, BIG)
        pairs = {}
        if len(A) and len(G):
            r, c = _assign(cost)
            pairs = {int(i): int(j) for i, j in zip(r, c) if cost[i, j] < BIG}
        results = []
        for i, (a, ak, pa, Ca) in enumerate(A):
            inside = [j for j in range(len(G)) if D2[i, j] <= g["gate_chi2"] and EU[i, j] <= g["euclid_limit_m"]]
            chk = {"location_uncertainty": None, "spatial_consistency": None, "target_identity": None,
                   "thermal_support": None, "depth_consistency": None}
            r = {"aerial_candidate_id": a.get("candidate_id"), "aerial_key": ak,
                 "aerial_xy_m": [round(float(v), 3) for v in pa[:2]],
                 "aerial_sigma_h_m": round(float(math.sqrt(max(np.linalg.eigvalsh(Ca[:2, :2]).max(), 0.0))), 3),
                 "ground_target_id": None, "ground_report_key": None, "mahalanobis_d2": None, "euclidean_m": None,
                 "checks": chk, "reasons": [], "victim_key": None, "duplicate_of_existing_victim": False,
                 "motion_authorized": False}
            if not inside:
                j_near = int(np.argmin(D2[i])) if len(G) else None
                if j_near is not None and np.isfinite(D2[i, j_near]):
                    r.update(mahalanobis_d2=round(float(D2[i, j_near]), 3), euclidean_m=round(float(EU[i, j_near]), 3),
                             nearest_ground_target_id=G[j_near][0]["target_id"])
                vis = ground_view(pa[:2]) if ground_view is not None else None
                if vis is False:
                    r["status"] = "NOT_IN_GROUND_VIEW"
                    r["reasons"].append("aerial_candidate_not_yet_in_ground_camera_view")
                else:
                    r["status"] = "NOT_REACQUIRED"
                    r["reasons"].append("no_ground_target_within_gate_and_euclid_limit")
                    if vis is None:
                        r["reasons"].append("ground_view_unknown")
                it, new, merged = self.registry.resolve(pa, Ca, aerial_ids=[ak], stamp_ns=stamp_ns)
                r["victim_key"], r["duplicate_of_existing_victim"] = it["victim_key"], not new
                r["request_reobservation"] = True
                results.append(r)
                continue
            j = pairs.get(i, inside[0])
            t, gk, al, pg, Cg, src = G[j]
            r.update(ground_target_id=t["target_id"], ground_report_key=gk, ground_position_source=src,
                     mahalanobis_d2=round(float(D2[i, j]), 3), euclidean_m=round(float(EU[i, j]), 3))
            chk["location_uncertainty"] = bool(D2[i, j] <= g["gate_chi2"])
            hist = self.aerial_hist.get(ak) or [pa[:2]]
            chk["spatial_consistency"] = bool(EU[i, j] <= g["euclid_limit_m"] and all(
                float(np.linalg.norm(h - pg[:2])) <= g["euclid_limit_m"] for h in hist))
            idn = t.get("identity") or {}
            prev = self.bind.get(ak)
            conflict = prev is not None and prev != gk and prev not in al
            chk["target_identity"] = bool(idn.get("status") == "STABLE" and not conflict and len(inside) == 1)
            th = t.get("thermal") or {}
            chk["thermal_support"] = bool(a.get("thermal_support") and (th.get("thermal_observation_count") or 0) >= 1)
            gd = "depth" in (t.get("sensors_used") or [])
            sz = (t.get("size_check") or {}).get("status")
            dz = abs(float(pa[2] - (pg[2] + g["ground_frame_z_offset_m"]))) if len(pa) > 2 and len(pg) > 2 else None
            sz_ok = sz != "TOO_SMALL_FOR_HUMAN"
            z_ok = True if dz is None else dz <= g["z_sigma_k"] * math.sqrt(max(Ca[2, 2] + Cg[2, 2], 1e-6))
            chk["depth_consistency"] = bool(gd and sz_ok and a.get("depth_valid") is not False and z_ok)
            r["height_difference_m"] = None if dz is None else round(dz, 3)
            # kara dogrulamasi: dogrulama duzeyi MULTI_OBSERVATION_CONFIRMED, kimlik STABLE, boyut insan icin kucuk degil
            # (iz o an LOST_TEMPORARY olabilir: duran robotta tekrar kareleri yeni gozlem sayilmaz)
            conf = bool(t.get("evidence_level") == "MULTI_OBSERVATION_CONFIRMED" and idn.get("status") == "STABLE"
                        and sz_ok)
            if len(inside) > 1:
                r["status"] = "AMBIGUOUS"
                r["reasons"].append("multiple_ground_targets_within_gate")
                r["ambiguous_with"] = [G[k][0]["target_id"] for k in inside if k != j]
            elif conflict:
                r["status"] = "IDENTITY_CONFLICT"
                r["reasons"].append(f"aerial_candidate_previously_matched_to_{prev}")
            elif all(chk.values()) and (conf or not g["require_confirmed"]):
                r["status"] = "REACQUIRED_CONFIRMED"
            else:
                r["status"] = "REACQUIRED_UNCONFIRMED"
                r["reasons"] += [f"check_failed:{k}" for k, v in chk.items() if not v]
                if not conf:
                    r["reasons"].append("ground_target_not_multi_observation_confirmed")
            if r["status"] in ("REACQUIRED_CONFIRMED", "REACQUIRED_UNCONFIRMED") and prev is None:
                self.bind[ak] = gk
            keys = [gk] + al if r["status"] in ("REACQUIRED_CONFIRMED", "REACQUIRED_UNCONFIRMED") else []
            it, new, merged = self.registry.resolve(pa, Ca, aerial_ids=[ak], ground_keys=keys, stamp_ns=stamp_ns)
            r["victim_key"], r["duplicate_of_existing_victim"] = it["victim_key"], not new
            r["registry_merged_records"] = merged
            r["request_reobservation"] = r["status"] != "REACQUIRED_CONFIRMED"
            results.append(r)
        # yalniz karada gorulen (hava adayi olmayan) raporlanabilir hedefler de kayda girer (ayni kisi tek anahtar)
        matched = {r["ground_report_key"] for r in results if r.get("ground_report_key")}
        ground_only = []
        for t, gk, al, pg, Cg, src in G:
            if gk in matched or not (t.get("evidence_level") == "MULTI_OBSERVATION_CONFIRMED"
                                     and (t.get("identity") or {}).get("status") == "STABLE"
                                     and (t.get("size_check") or {}).get("status") != "TOO_SMALL_FOR_HUMAN"):
                continue
            it, new, _ = self.registry.resolve(pg, Cg, ground_keys=[gk] + al, stamp_ns=stamp_ns)
            ground_only.append({"ground_target_id": t["target_id"], "ground_report_key": gk,
                                "victim_key": it["victim_key"], "duplicate_of_existing_victim": not new})
        counts = {}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {"schema": SCHEMA, "stamp_ns": int(stamp_ns), "aerial_candidates_considered": len(A),
                "ground_targets_considered": len(G), "status_counts": counts, "matches": results,
                "ground_only_reportable": ground_only, "unique_victims": len(self.registry.items),
                "registry": self.registry.summary(),
                "thresholds": {k: g[k] for k in ("gate_chi2", "euclid_limit_m", "z_sigma_k")},
                "motion_authorized": False}


def ground_view_checker(trt, T_map_odom, stamp_ns, max_range_m=None):
    """Istege bagli yardimci: map noktasi son kara kamera pozunda goruntu icinde ve visible_miss_max_range_m
    menzilinde mi (duz zemin, z = 0.2 m). T_map_odom=(x, y, yaw). Poz yoksa None."""
    tk = trt.tracker
    T, _ = tk.poses.lookup(int(stamp_ns))
    if T is None:
        return lambda xy: None
    rng = max_range_m or tk.cfg["lifecycle"]["visible_miss_max_range_m"]
    x, y, yaw = T_map_odom
    T_oc = T @ tk.T_base_cam

    def f(xy):
        dx, dy = xy[0] - x, xy[1] - y
        po = np.array([math.cos(-yaw) * dx - math.sin(-yaw) * dy, math.sin(-yaw) * dx + math.cos(-yaw) * dy, 0.2 - 0.21])
        pc = np.linalg.solve(T_oc, np.append(po, 1.0))[:3]
        uv = tk.loc.project(pc)
        return bool(uv is not None and 0 <= uv[0] < tk.W and 0 <= uv[1] < tk.H and 0 < pc[2] <= rng)
    return f
