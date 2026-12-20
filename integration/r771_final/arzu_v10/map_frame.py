#!/usr/bin/env python3
"""V8 World -> Map donusumu (Esra 16.12.2026, madde 4).

Donusum bu modulde SABIT DEGILDIR: Esra'nin kalibrasyon modulu (registration_*) cikti verir, bu sinif onu calisma
zamaninda alir. Gercek kazazede ya da sabit dunya koordinati girdi degildir. Donusum yokken harita konumu uretilmez
(available=False); hava adaylari map'e cevrilemez ve eslestirilmez.

Esra'nin kayit cikti bicimi (experiments/r19_3/evidence/registration.json):
  {"world_from_map": {"xy_m": [x, y], "yaw_deg": d}, "registration_validated": bool, "p90_nn_error_m": e, ...}
  p_world = R(yaw) p_map + t    ->   p_map = R(-yaw) (p_world - t)
Kullanim:
  wm = WorldMapTransform(); wm.set_from_registration(json_dict_or_path)     # ya da wm.set_world_from_map(...)
  xy_map, C_map = wm.world_to_map(xy_world, C_world)
"""
import json
import math
from pathlib import Path

import numpy as np

DEFAULT_SIGMA_XY_M = 0.25      # kayit dosyasinda hata yoksa temkinli baslangic degeri (kalibrasyon modulu yerine koyar)
DEFAULT_SIGMA_YAW_DEG = 1.0


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class WorldMapTransform:
    def __init__(self):
        self.t = None
        self.yaw = None
        self.validated = False
        self.source = None
        self.sigma_xy = DEFAULT_SIGMA_XY_M
        self.sigma_yaw = math.radians(DEFAULT_SIGMA_YAW_DEG)
        self.updated_at_ns = None

    @property
    def available(self):
        return self.t is not None

    def set_world_from_map(self, xy, yaw_rad, validated=False, source="", sigma_xy_m=None, sigma_yaw_rad=None,
                           stamp_ns=None):
        self.t = np.asarray(xy, float)[:2].copy()
        self.yaw = float(yaw_rad)
        self.validated = bool(validated)
        self.source = str(source)
        if sigma_xy_m is not None:
            self.sigma_xy = float(sigma_xy_m)
        if sigma_yaw_rad is not None:
            self.sigma_yaw = float(sigma_yaw_rad)
        self.updated_at_ns = stamp_ns

    def set_from_registration(self, reg, stamp_ns=None):
        """Esra'nin registration.json'u (dosya yolu ya da dict). 'world_from_map' yoksa ValueError."""
        if isinstance(reg, (str, Path)):
            reg = json.loads(Path(reg).read_text(encoding="utf-8"))
        wfm = reg.get("world_from_map")
        if not wfm or "xy_m" not in wfm or "yaw_deg" not in wfm:
            raise ValueError("registration: world_from_map{xy_m,yaw_deg} yok")
        sig = reg.get("p90_nn_error_m")
        self.set_world_from_map(wfm["xy_m"], math.radians(float(wfm["yaw_deg"])),
                                validated=bool(reg.get("registration_validated", False)),
                                source=str(reg.get("source", "registration")),
                                sigma_xy_m=None if sig is None else max(float(sig), 0.05), stamp_ns=stamp_ns)

    def clear(self):
        self.t = None
        self.yaw = None
        self.validated = False

    def world_to_map(self, xy, C=None):
        """(xy_map, C_map) ya da donusum yoksa (None, None). Belirsizlik: dondurulmus kovaryans + donusum belirsizligi
        (konum sigma_xy^2 I + yonelim sigma_yaw * yaricap)."""
        if not self.available:
            return None, None
        xy = np.asarray(xy, float)[:2]
        R = _rot(-self.yaw)
        p = R @ (xy - self.t)
        C = np.zeros((2, 2)) if C is None else np.asarray(C, float)[:2, :2]
        r2 = float(p @ p)
        Cm = R @ C @ R.T + (self.sigma_xy ** 2 + (self.sigma_yaw ** 2) * r2) * np.eye(2)
        return p, Cm

    def map_to_world(self, xy):
        if not self.available:
            return None
        return _rot(self.yaw) @ np.asarray(xy, float)[:2] + self.t

    def info(self):
        val = getattr(self, "validation", None)
        if val is not None:
            vs = val["status"]
        else:
            vs = "VALIDATED" if (self.available and self.validated) else ("NOT_VALIDATED" if self.available else "UNAVAILABLE")
        return {"available": self.available, "validated": self.validated, "source": self.source,
                "sigma_xy_m": self.sigma_xy, "sigma_yaw_deg": round(math.degrees(self.sigma_yaw), 3),
                "validation_status": vs, "validation_reasons": (val or {}).get("reasons", [])}


# ====================================================================== V9: dogrulama (Esra V9 madde 2)
CHI2_95_2D = 5.991          # target_manager.DEFAULTS["gate_chi2"] ile ayni (chi2 2 sd %95); yeni esik degil


def validate_registration(reg):
    """Esra'nin registration.json ciktisini denetler. Yeni karar esigi eklemez; alanlarin varligini/sonlulugunu ve
    Esra'nin kendi 'registration_validated' bayragini okur.
    Donus: {"status": VALIDATED | NOT_VALIDATED | INVALID, "reasons": [...], "quality": {...}}"""
    if isinstance(reg, (str, Path)):
        try:
            reg = json.loads(Path(reg).read_text(encoding="utf-8"))
        except Exception as e:
            return {"status": "INVALID", "reasons": [f"unreadable:{type(e).__name__}"], "quality": {}}
    if not isinstance(reg, dict):
        return {"status": "INVALID", "reasons": ["not_an_object"], "quality": {}}
    reasons = []
    wfm = reg.get("world_from_map") or {}
    xy, yaw = wfm.get("xy_m"), wfm.get("yaw_deg")
    ok_xy = isinstance(xy, (list, tuple)) and len(xy) >= 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in xy[:2])
    ok_yaw = isinstance(yaw, (int, float)) and not isinstance(yaw, bool) and math.isfinite(yaw)
    if not ok_xy:
        reasons.append("world_from_map.xy_m_missing_or_not_finite")
    if not ok_yaw:
        reasons.append("world_from_map.yaw_deg_missing_or_not_finite")
    p90 = reg.get("p90_nn_error_m")
    bad_p90 = False
    if p90 is None:
        reasons.append("p90_nn_error_m_missing_default_sigma_used")
    elif not (isinstance(p90, (int, float)) and math.isfinite(p90) and p90 >= 0):
        reasons.append("p90_nn_error_m_not_finite")
        bad_p90 = True
    if reg.get("ground_truth_used") is True:
        reasons.append("registration_flag_gt_used_true")
    quality = {k: reg.get(k) for k in ("status", "source", "p90_nn_error_m", "median_nn_error_m",
                                         "within_025_fraction", "occupied_coverage_fraction",
                                         "alternative_cost_gap", "ground_truth_used", "localization_validated")
               if k in reg}
    if not (ok_xy and ok_yaw) or bad_p90 or reg.get("ground_truth_used") is True:
        return {"status": "INVALID", "reasons": reasons, "quality": quality}
    if reg.get("registration_validated") is not True:
        reasons.append("registration_validated_false")
        return {"status": "NOT_VALIDATED", "reasons": reasons, "quality": quality}
    return {"status": "VALIDATED", "reasons": reasons, "quality": quality}


_V8_SET_FROM_REG = WorldMapTransform.set_from_registration


def _wm_set_from_registration_v9(self, reg, stamp_ns=None):
    """V8 set_from_registration + V9 dogrulama sonucu (self.validation). INVALID ise donusum kurulmaz (ValueError)."""
    if isinstance(reg, (str, Path)):
        reg = json.loads(Path(reg).read_text(encoding="utf-8"))
    val = validate_registration(reg)
    if val["status"] == "INVALID":
        self.clear()
        self.validation = val
        raise ValueError("registration INVALID: " + ",".join(val["reasons"]))
    _V8_SET_FROM_REG(self, reg, stamp_ns)
    self.validated = val["status"] == "VALIDATED"
    self.validation = val


WorldMapTransform.set_from_registration = _wm_set_from_registration_v9


class WorldMapConsistency:
    """Calisma zamaninda (GT'siz) World->Map dogrulamasi: ayni kazazedenin hava konumu (World->Map ile map'e
    cevrilmis) ile kara robotunun map'te olctugu konum karsilastirilir.
      d2 = e^T (C_hava + C_kara)^-1 e,   e = kara - hava
    Donusum dogru ve belirsizlikler gercekciyse d2 ~ chi2(2): %95'i 5.991 altinda kalir. Sistematik donusum hatasi
    tum kazazedelerde ayni yone kayma olarak gorunur (ortalama artik vektoru ve onun d2'si).
    Durum: INSUFFICIENT_DATA (< min_victims kazazede), CONSISTENT, INCONSISTENT (medyan d2 > 5.991).
    Karar vermez, donusumu degistirmez; yalniz raporlar."""

    def __init__(self, min_victims=2, gate_chi2=CHI2_95_2D, world_map=None):
        self.pairs = {}
        self.world_map = world_map          # V9.1: donusumun beyan ettigi belirsizlik (ortak kayma testi)
        self.min_victims = int(min_victims)
        self.gate = float(gate_chi2)

    def add(self, victim_id, aerial_xy, C_aerial, ground_xy, C_ground, stamp_ns=None):
        e = np.asarray(ground_xy, float)[:2] - np.asarray(aerial_xy, float)[:2]
        S = np.asarray(C_aerial, float)[:2, :2] + np.asarray(C_ground, float)[:2, :2]
        try:
            d2 = float(e @ np.linalg.solve(S, e))
        except np.linalg.LinAlgError:
            d2 = float("inf")
        self.pairs[victim_id] = {"victim_id": victim_id,
                                 "residual_xy_m": [round(float(e[0]), 3), round(float(e[1]), 3)],
                                 "residual_m": round(float(np.linalg.norm(e)), 3), "d2": round(d2, 3),
                                 "within_95": bool(d2 <= self.gate), "S": S, "stamp_ns": stamp_ns,
                                 "Ct": self._transform_cov(aerial_xy)}
        return {k: v for k, v in self.pairs[victim_id].items() if k not in ("S", "Ct")}

    def summary(self):
        ps = list(self.pairs.values())
        out = {"n_victims": len(ps), "gate_chi2": self.gate,
               "pairs": [{k: v for k, v in p.items() if k not in ("S", "Ct")} for p in ps]}
        if len(ps) < self.min_victims:
            out.update(status="INSUFFICIENT_DATA", median_d2=None, mean_residual_xy_m=None, mean_residual_d2=None,
                       systematic_offset_suspected=None)
            return out
        d2 = sorted(p["d2"] for p in ps)
        n = len(d2)
        med = d2[n // 2] if n % 2 else 0.5 * (d2[n // 2 - 1] + d2[n // 2])
        E = np.array([p["residual_xy_m"] for p in ps], float)
        mean = E.mean(0)
        Sm = sum(p["S"] for p in ps) / (n ** 2)        # ortalamanin kovaryansi (kazazedeler arasi bagimsizlik varsayimi)
        try:
            md2 = float(mean @ np.linalg.solve(Sm, mean))
        except np.linalg.LinAlgError:
            md2 = float("inf")
        off = self._common_offset(ps)
        status = "CONSISTENT" if med <= self.gate else "INCONSISTENT"
        if status == "CONSISTENT" and off is not None and off["offset_suspected"]:
            status = "OFFSET_SUSPECTED"
        out.update(status=status, median_d2=round(med, 3),
                   mean_residual_xy_m=[round(float(mean[0]), 3), round(float(mean[1]), 3)],
                   mean_residual_d2=round(md2, 3),
                   systematic_offset_suspected=bool(md2 > self.gate or (off or {}).get("offset_suspected")),
                   common_offset=off)
        return out

    def _transform_cov(self, xy_map):
        """Donusumun kendi (beyan edilen) belirsizligi bu noktada: sigma_xy^2 + (sigma_yaw * r)^2. Tum kazazedelerde
        ORTAK hatadir (her kazazedeye bagimsiz gurultu gibi eklenmemeli)."""
        wm = self.world_map
        if wm is None or not wm.available:
            return None
        r2 = float(np.sum(np.asarray(xy_map, float)[:2] ** 2))
        return (wm.sigma_xy ** 2 + (wm.sigma_yaw ** 2) * r2) * np.eye(2)

    def _common_offset(self, ps):
        """V9.1 ortak kayma testi (Esra V9.1 madde 4). Kasitli kayit kaymasi tum kazazedelerde AYNI artik vektorudur.
        1) Kazazede basina olcum kovaryansi M_i = S_i - Ct_i (donusum terimi ayrilir; S_i zaten Ct_i'yi icerir).
        2) Ortak kayma tahmini d = (sum M_i^-1)^-1 sum M_i^-1 e_i ve kovaryansi Cd = (sum M_i^-1)^-1.
        3) Kayit dosyasinin beyan ettigi belirsizlik Ct (ortalama) ile karsilastirma:
              d2_claim = d^T (Ct + Cd)^-1 d     (tahmin gurultusu dahil; chi2 2 sd %95 = 5.991, yeni esik degil)
              d2_claim_only = d^T Ct^-1 d        (yalniz beyan edilen kayit belirsizligi)
           Ek kosul: kazazede artiklarinin hepsi ayni yonu gostermeli (e_i . d_hat >= |d|/2).
        offset_suspected = n >= 2 VE yon tutarli VE (d2_claim > gate VEYA d2_claim_only > gate).
        Yalniz uyari uretir; donusumu ya da hicbir guvenlik esigini degistirmez."""
        rows = [p for p in ps if p.get("Ct") is not None]
        if len(rows) < self.min_victims:
            return None
        Wsum = np.zeros((2, 2))
        b = np.zeros(2)
        for p in rows:
            M = p["S"] - p["Ct"]
            w, V = np.linalg.eigh(0.5 * (M + M.T))
            M = V @ np.diag(np.maximum(w, 1e-4)) @ V.T          # sayisal taban (PSD)
            Mi = np.linalg.inv(M)
            Wsum += Mi
            b += Mi @ np.asarray(p["residual_xy_m"], float)
        Cd = np.linalg.inv(Wsum)
        d = Cd @ b
        Ct = sum(p["Ct"] for p in rows) / len(rows)
        nd = float(np.linalg.norm(d))
        try:
            d2c = float(d @ np.linalg.solve(Ct + Cd, d))
            d2o = float(d @ np.linalg.solve(Ct, d))
        except np.linalg.LinAlgError:
            return None
        same_dir = nd > 0 and all(float(np.asarray(p["residual_xy_m"], float) @ d) / nd >= 0.5 * nd for p in rows)
        return {"offset_xy_m": [round(float(d[0]), 3), round(float(d[1]), 3)], "offset_m": round(nd, 3),
                "offset_sigma_h_m": round(float(np.sqrt(0.5 * np.trace(Cd))), 3),
                "claimed_transform_sigma_h_m": round(float(np.sqrt(0.5 * np.trace(Ct))), 3),
                "d2_vs_claim_with_estimate_noise": round(d2c, 3), "d2_vs_claim_only": round(d2o, 3),
                "residuals_same_direction": bool(same_dir), "n_victims": len(rows), "gate_chi2": self.gate,
                "offset_suspected": bool(same_dir and (d2c > self.gate or d2o > self.gate))}
