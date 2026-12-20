#!/usr/bin/env python3
"""V6.3 kovaryans tabanli hedef eslestirme (Esra 15.12.2026 istegi).

Gorev noktasi (ornek: supervisor'in kazazede noktasi victim.xy, map cercevesi) ile takipcinin hedefleri arasinda
Mahalanobis eslestirmesi. Sabit Oklid esigi (ornek: Sahra'nin 0,30 m kontrolu) DEGISTIRILMEZ; bu modul ek bilgi verir:
  * hedef kovaryansi (position_map_m: iz fuzyonu + govde modeli tabani + map TF belirsizligi),
  * istenirse ek lokalizasyon kovaryansi (ornek: AMCL), gorev noktasi belirsizligi,
  * d2 = e^T S^-1 e, kapi chi2(2 sd) %95 = 5,991 (istatistik tablosu; veriye gore ayarlanmadi).
Durum:
  MATCH         tek aday kapinin icinde
  AMBIGUOUS     birden fazla farkli hedef kapinin icinde (yakin kazazedeler)  -> yeniden gozlem
  NO_MATCH      aday var ama hicbiri kapinin icinde degil (yanlis hedef olabilir) -> yeniden gozlem
  NO_CANDIDATE  rapor edilebilecek konumu olan hedef yok                     -> yeniden gozlem
euclid_limit_m verilirse (oneri: Sahra'nin 0,30 m'si) kapidaki tek aday bu sinirin disindaysa MATCH yerine NO_MATCH
(euclidean_limit_exceeded). Test (sim): Mahalanobis tek basina, kazazedenin hedefi listede yokken %10-14 baska hedefe
MATCH verdi; 0,30 m ile birlikte %0. Bu yuzden tek basina kullanilmamali.
request_reobservation: durum MATCH degilse ya da eslesen hedef dogrulanmamis / su an gorulmuyor / belirsizligi
max_sigma_m'den buyukse True. Bu modul hareket komutu uretmez; karar supervisor'dadir.

Kullanim:
  from target_matching import match_point
  out = tracker.step(...)
  m = match_point(out["targets"], victim_xy_map, extra_cov_xy=amcl_cov_2x2, euclid_limit_m=0.30)  # position_map_m ile
  m = match_point(out["targets"], victim_xy_map, T_map_odom=(x, y, yaw), extra_cov_xy=amcl_cov_2x2,
                  euclid_limit_m=0.30)                                                 # odom + TF ile
"""
import math

import numpy as np

CHI2_2D = {0.90: 4.605, 0.95: 5.991, 0.99: 9.210}
DEFAULTS = {"confidence": 0.95, "max_sigma_m": 0.5, "require_confirmed": True}


def _xy_cov(block):
    if not block or block.get("xyz_m") is None or block.get("covariance_m2") is None:
        return None, None
    p = np.asarray(block["xyz_m"][:2], float)
    C = np.asarray(block["covariance_m2"], float)[:2, :2]
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(C)):
        return None, None
    return p, C


def target_xy_cov(target, T_map_odom=None):
    """Hedefin map cercevesinde (xy, 2x2 kovaryans). T_map_odom=(x, y, yaw) verilirse odom tahmini donusturulur
    (TF belirsizligi extra_cov_xy ile eklenmeli); verilmezse position_map_m kullanilir."""
    if T_map_odom is not None:
        p, C = _xy_cov(target["position"]["estimated_center"].get("odom"))
        if p is None:
            return None, None, "no_odom_estimate"
        x, y, yaw = T_map_odom
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        return R @ p + np.array([x, y]), R @ C @ R.T, "odom+T_map_odom"
    pm = target.get("position_map_m")
    p, C = _xy_cov(pm)
    if p is None:
        return None, None, "no_map_position"
    return p, C, "position_map_m" + ("" if pm.get("reliable", True) else "(not_reliable)")


def match_point(targets, point_xy, T_map_odom=None, extra_cov_xy=None, point_sigma_m=0.0, confidence=None,
                max_sigma_m=None, require_confirmed=None, euclid_limit_m=None):
    conf = confidence or DEFAULTS["confidence"]
    gate = CHI2_2D[conf]
    max_sig = DEFAULTS["max_sigma_m"] if max_sigma_m is None else max_sigma_m
    req_conf = DEFAULTS["require_confirmed"] if require_confirmed is None else require_confirmed
    q = np.asarray(point_xy, float)[:2]
    extra = np.zeros((2, 2)) if extra_cov_xy is None else np.asarray(extra_cov_xy, float)[:2, :2]
    extra = extra + np.eye(2) * point_sigma_m ** 2
    cands = {}
    for t in targets:
        if t.get("state") == "EXPIRED":
            continue
        rep = t.get("report") or {}
        if (t.get("identity") or {}).get("possible_duplicate_of"):
            continue                                        # olasi kopya: asil hedef aday olarak sayilir
        p, C, src = target_xy_cov(t, T_map_odom)
        if p is None:
            continue
        S = C + extra
        e = p - q
        try:
            d2 = float(e @ np.linalg.solve(S, e))
        except np.linalg.LinAlgError:
            continue
        ev, evec = np.linalg.eigh(S)
        key = rep.get("report_key") or t["target_id"]
        c = {"target_id": t["target_id"], "report_key": key, "state": t.get("state"),
             "reportable": bool(rep.get("reportable")), "observed_this_frame": bool(t.get("observed_this_frame")),
             "position_source": src, "xy_m": [round(float(v), 3) for v in p],
             "euclidean_m": round(float(np.linalg.norm(e)), 3), "mahalanobis_d2": round(d2, 3),
             "in_gate": d2 <= gate,
             "sigma_major_m": round(float(math.sqrt(max(ev[-1], 0.0))), 3),
             "sigma_minor_m": round(float(math.sqrt(max(ev[0], 0.0))), 3),
             "error_along_major_m": round(float(abs(e @ evec[:, -1])), 3),
             "error_along_minor_m": round(float(abs(e @ evec[:, 0])), 3)}
        if key not in cands or d2 < cands[key]["mahalanobis_d2"]:
            cands[key] = c
    cl = sorted(cands.values(), key=lambda c: c["mahalanobis_d2"])
    inside = [c for c in cl if c["in_gate"]]
    reasons = []
    if not cl:
        status, best = "NO_CANDIDATE", None
        reasons.append("no_target_with_position")
    elif not inside:
        status, best = "NO_MATCH", cl[0]
        reasons.append("no_target_within_gate")
    elif len(inside) > 1:
        status, best = "AMBIGUOUS", inside[0]
        reasons.append("multiple_targets_within_gate")
    else:
        status, best = "MATCH", inside[0]
    if best is not None and status == "MATCH" and euclid_limit_m is not None and best["euclidean_m"] > euclid_limit_m:
        status = "NO_MATCH"                                 # kapi icinde ama sabit Oklid sinirinin disinda
        reasons.append("euclidean_limit_exceeded")
    if best is not None and status == "MATCH":
        if req_conf and not best["reportable"]:
            reasons.append("matched_target_not_reportable")
        if best["state"] == "LOST_TEMPORARY" or not best["observed_this_frame"]:
            reasons.append("matched_target_not_observed_now")
        if best["sigma_major_m"] > max_sig:
            reasons.append("uncertainty_too_large")
    out = {"status": status, "request_reobservation": status != "MATCH" or bool(reasons), "reasons": reasons,
           "target_id": best["target_id"] if best else None, "report_key": best["report_key"] if best else None,
           "point_xy_m": [round(float(v), 3) for v in q], "confidence": conf, "gate_chi2": gate,
           "mahalanobis_d2": best["mahalanobis_d2"] if best else None,
           "euclidean_m": best["euclidean_m"] if best else None,
           "sigma_major_m": best["sigma_major_m"] if best else None,
           "candidates": cl[:5], "motion_authorized": False}
    if euclid_limit_m is not None and best is not None:
        out["euclidean_within_limit"] = best["euclidean_m"] <= euclid_limit_m
        out["euclidean_limit_m"] = euclid_limit_m
    return out
