#!/usr/bin/env python3
"""V9 gozlem noktasinda ayni kazazedenin dogrulanmasi (Esra V9 madde 4).

Kara araci R18 gorevinin gozlem noktasina geldiginde cagrilir:
    res = ArrivalVerifier(mgr).verify(target_id, stamp_ns)
target_id: R18 gorevindeki kazazede kimligi (hava taramasinin V00x'i). Hedef konum, gorevde gonderilen hava konumudur
(v.survey). Dogrulama YALNIZ kara robotunun GUNCEL penceresindeki gozlemlerle yapilir; gecmis goruntu (eski pencere,
hava gozlemi, tarihsel MULTI_OBSERVATION_CONFIRMED) guncel dogrulama sayilmaz.

Olcutlerin HEPSI (yeni esik yok; V8 TargetManager ayarlari):
  1. CURRENT_GROUND_CONFIRMATION  kazazedenin tarihsel kara dogrulamasi var VE son window_s (2 s) icinde >= 2 bagimsiz
                                  KARA gozlemi, >= 1'i RGB+termal (hava gozlemleri sayilmaz)
  2. RGB_THERMAL_DEPTH            penceredeki kara gozlemlerinde rgb, termal ve derinlik sensorlerinin uucu de var
  3. FRESH_GROUND_POSITION        kara konumu penceredeki son gozlemden (<= window_s)
  4. SAME_VICTIM                  kara konumu ile gorevdeki hava konumu ayni kazazede kapisinda:
                                  Mahalanobis d2 <= gate_chi2 (5.991) VE oklid <= euclid_limit_m (1.0 m)
                                  (kara izi bu kazazede kimligine bagli olmali: kimlik yonetimi TargetManager'da)
  5. UNAMBIGUOUS                  ayni kapida GUNCEL olarak gorulen baska kazazede yok VE (V9.1) bu kimlige ayni
                                  karede iki ayri tespit baglanmamis (yakin kisiler; belirsizse dogrulama yok)
Durumlar: SAME_VICTIM_VERIFIED | NOT_CURRENTLY_CONFIRMED | MODALITY_MISSING | POSITION_INCONSISTENT | AMBIGUOUS |
          NOT_OBSERVED_BY_GROUND | UNKNOWN_TARGET | NO_TARGET_POSITION
motion_authorized her zaman false. Bu sonuc Supervisor'in kendi varis/mesafe denetimlerinin yerine gecmez.
"""
import math

import numpy as np

SCHEMA = "rescue_arrival_verification_v9"


def _mahal(a, Ca, b, Cb):
    e = np.asarray(a, float)[:2] - np.asarray(b, float)[:2]
    try:
        d2 = float(e @ np.linalg.solve(np.asarray(Ca)[:2, :2] + np.asarray(Cb)[:2, :2], e))
    except np.linalg.LinAlgError:
        d2 = float("inf")
    return d2, float(np.linalg.norm(e)), e


class ArrivalVerifier:
    def __init__(self, mgr, consistency=None):
        self.mgr = mgr
        self.c = mgr.c
        self.consistency = consistency          # map_frame.WorldMapConsistency (istege bagli)
        self.log = []

    def _ground_window(self, v, stamp_ns):
        w = self.mgr._window(v, stamp_ns)
        return [o for o in w if o[4] == "ground"]

    def _fresh_ground(self, v, stamp_ns):
        g = v.pos.get("ground")
        if g is None:
            return None, None
        if (stamp_ns - g[2]) / 1e9 > self.c["window_s"]:
            return None, None
        return g[0], g[1]

    def verify(self, target_id, stamp_ns, target_xy=None, target_cov=None):
        stamp_ns = int(stamp_ns)
        v = self.mgr._by_id(target_id)
        if v is None:                              # kimlik birlesmisse (MERGED) yeni kimligi bul
            for e in reversed(self.mgr.events):
                if e.get("event") == "MERGED" and e.get("dropped") == target_id:
                    v = self.mgr._by_id(e["kept"])
                    break
        out = {"schema": SCHEMA, "target_id": target_id, "stamp_ns": stamp_ns, "motion_authorized": False}
        if v is None:
            out.update(status="UNKNOWN_TARGET", checks={}, reasons=["target_id_not_in_registry"])
            self.log.append(out)
            return out
        out["victim_id"] = v.id
        rec = v.survey
        if target_xy is None and rec is not None:
            target_xy, target_cov = rec["map_xy"], rec["covariance_m2"]
        if target_xy is None:
            out.update(status="NO_TARGET_POSITION", checks={}, reasons=["no_aerial_survey_position"])
            self.log.append(out)
            return out
        txy = np.asarray(target_xy, float)
        tC = np.asarray(target_cov if target_cov is not None else np.eye(2) * 0.01, float)

        gw = self._ground_window(v, stamp_ns)
        n_rgbth = sum(1 for o in gw if o[3])
        sensors = sorted({s for o in gw for s in (o[5] if len(o) > 5 else ())})
        gp, gC = self._fresh_ground(v, stamp_ns)
        checks = {
            "CURRENT_GROUND_CONFIRMATION": bool(v.hist_confirmed and len(gw) >= self.c["min_independent"]
                                                and n_rgbth >= self.c["min_rgb_thermal_in_window"]),
            "RGB_THERMAL_DEPTH": all(s in sensors for s in ("rgb", "thermal", "depth")),
            "FRESH_GROUND_POSITION": gp is not None,
        }
        same = None
        if gp is not None:
            d2, eu, e = _mahal(gp, gC, txy, tC)
            same = {"d2": round(d2, 3), "dist_m": round(eu, 3), "residual_xy_m": [round(float(e[0]), 3),
                                                                                 round(float(e[1]), 3)],
                    "gate_chi2": self.c["gate_chi2"], "euclid_limit_m": self.c["euclid_limit_m"]}
            checks["SAME_VICTIM"] = bool(d2 <= self.c["gate_chi2"] and eu <= self.c["euclid_limit_m"])
        else:
            checks["SAME_VICTIM"] = False
        others = []
        for o in self.mgr.victims:
            if o is v:
                continue
            op, oC = self._fresh_ground(o, stamp_ns)
            if op is None or not self._ground_window(o, stamp_ns):
                continue
            d2o, euo, _ = _mahal(op, oC, txy, tC)
            others.append({"victim_id": o.id, "d2": round(d2o, 3), "dist_m": round(euo, 3),
                           "in_gate": bool(d2o <= self.c["gate_chi2"] and euo <= self.c["euclid_limit_m"])})
        mp = getattr(v, "multi_person", None)
        checks["UNAMBIGUOUS"] = not any(x["in_gate"] for x in others) and not mp

        historical_only = bool(v.hist_confirmed and not checks["CURRENT_GROUND_CONFIRMATION"])
        if not gw:
            status = "NOT_OBSERVED_BY_GROUND"
        elif not checks["CURRENT_GROUND_CONFIRMATION"]:
            status = "NOT_CURRENTLY_CONFIRMED"
        elif not checks["RGB_THERMAL_DEPTH"]:
            status = "MODALITY_MISSING"
        elif not checks["FRESH_GROUND_POSITION"] or not checks["SAME_VICTIM"]:
            status = "POSITION_INCONSISTENT"
        elif not checks["UNAMBIGUOUS"]:
            status = "AMBIGUOUS"
        else:
            status = "SAME_VICTIM_VERIFIED"
        if status == "NOT_OBSERVED_BY_GROUND" and any(x["in_gate"] for x in others):
            status = "POSITION_INCONSISTENT"        # hedefte baska kimlikli bir kara kazazedesi goruluyor
        reasons = [k for k, ok in checks.items() if not ok]
        out.update(status=status, checks=checks, reasons=reasons, same_victim=same, other_ground_victims=others,
                   historical_confirmation_only=historical_only,
                   window={"window_s": self.c["window_s"], "ground_independent_observations": len(gw),
                           "ground_rgb_thermal_observations": n_rgbth, "sensors": sensors,
                           "required": self.c["min_independent"]},
                   target_xy_map=[round(float(txy[0]), 3), round(float(txy[1]), 3)],
                   ground_xy_map=None if gp is None else [round(float(gp[0]), 3), round(float(gp[1]), 3)],
                   ground_track_ids=list(v.ground_track_ids), secondary_tracks=dict(v.secondary_tracks),
                   multi_person_evidence=mp,
                   range_to_center_m=v.range_m)
        # V9.1: goruldu ama RGB+termal eslesmesi yok (ortulu govde / RGB tespiti esik alti) -> farkli yonden bakis onerisi.
        # Esik ya da karar degismez; yalniz Supervisor/R18 icin oneri (hareket izni degil).
        if status == "NOT_CURRENTLY_CONFIRMED" and gw and n_rgbth < self.c["min_rgb_thermal_in_window"]:
            out["reobserve_hint"] = {"kind": "ALTERNATIVE_VIEW", "reason": "RGB_THERMAL_PAIR_MISSING",
                                     "sensors_seen": sensors, "suggested_min_bearing_change_deg": 90,
                                     "observation_range": "R18 gorevindeki ile ayni", "motion_authorized": False}
        if self.consistency is not None and gp is not None and rec is not None and status in (
                "SAME_VICTIM_VERIFIED", "POSITION_INCONSISTENT"):
            out["world_map_pair"] = self.consistency.add(v.id, txy, tC, gp, gC, stamp_ns)
        self.log.append(out)
        return out
