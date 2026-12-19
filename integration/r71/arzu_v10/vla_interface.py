#!/usr/bin/env python3
"""V8 VLA entegrasyon arayuzu (Esra 16.12.2026, madde 7): her cikarim sonunda makine tarafindan okunabilir JSON.

Her cikarim bir zarf (envelope) uretir; `targets` listesindeki her kayit sabit alan kumesine sahiptir.
motion_authorized HER ZAMAN false'tur (zarfta ve her hedefte): algilama modulu hareket yetkilendirmesinden sorumlu degil.
Alan aciklamalari V8_JSON_ARAYUZ.md dosyasindadir.
"""
import json

import numpy as np

SCHEMA = "rescue_perception_v9"          # V8 alanlarinin hepsi aynen; V9 yalniz alan ekler (V9_ENTEGRASYON_ARAYUZU.md)
TARGET_FIELDS = ("target_id", "stamp_ns", "frame_id", "map_xy", "position_uncertainty", "detection_confidence",
                 "sensor_support", "current_confirmation", "historical_confirmation", "independent_observation_count",
                 "last_seen_ns", "tracking_status", "recommended_observation", "motion_authorized")


def _f(x, nd=3):
    return None if x is None else round(float(x), nd)


def target_record(rec, stamp_ns, frame_id="map"):
    v = rec["victim"]
    w = rec["window"]
    return {
        "target_id": v.id,
        "stamp_ns": int(stamp_ns),
        "frame_id": frame_id,
        "map_xy": rec["map_xy"],
        "position_uncertainty": {"sigma_h_m": rec["position_uncertainty_m"], "status": rec["position_status"],
                                 "last_known_map_xy": rec["last_known_map_xy"]},
        "detection_confidence": _f(v.det_conf, 4),
        "sensor_support": {src: {"rgb": s["rgb"], "thermal": s["thermal"], "depth": s["depth"],
                                 "last_ns": s["last_ns"]} for src, s in v.support.items()},
        "current_confirmation": {"confirmed": bool(rec["current"]), "window_s": None,   # doldurulur: build_envelope
                                 "independent_observations": len(w), "rgb_thermal_observations": rec["n_rgbth"],
                                 "required": None},
        "historical_confirmation": {"confirmed": bool(v.hist_confirmed), "first_confirmed_ns": v.hist_first_ns,
                                    "last_confirmed_ns": v.hist_last_ns},
        "independent_observation_count": len(w),
        "last_seen_ns": v.last_seen_ns,
        "tracking_status": rec["status"],
        "recommended_observation": (rec.get("recommendation") or (None, []))[0],
        "motion_authorized": False,
        # --- madde 2: ek bilgiler
        "seen_current_frame": bool(rec["seen_current_frame"]),
        "last_reliable_observation_ns": v.last_obs_ns,
        "total_independent_observation_count": v.n_obs_total,
        "observation_content_hashes": [{"stamp_ns": o[0], "source": o[4], "content": o[1], **o[2],
                                        "sensors": list(o[5]) if len(o) > 5 else None} for o in w],
        "recommendation_reasons": (rec.get("recommendation") or (None, []))[1],
        "association": {"match_confidence": v.assoc_conf, "status": v.assoc_status,
                        "ground_ids": sorted(v.ground_keys), "aerial_ids": sorted(v.aerial_keys)},
        "visible_body_ratio": _f(v.vis_ratio),
        "reported": bool(v.reported),
        # --- V9 (alan eklendi; V8 alanlari degismedi)
        "confidence_score": _f(v.conf_score, 3),
        "identity": {"ground_track_ids": list(v.ground_track_ids), "secondary_tracks": dict(v.secondary_tracks),
                     "aerial_keys": sorted(v.aerial_keys)},
        "aerial_survey": None if getattr(v, "survey", None) is None else {
            k: v.survey.get(k) for k in ("status", "map_xy", "world_xy", "sigma_h_m", "aerial_observations",
                                         "aerial_rgb_thermal_observations", "detection_confidence_max",
                                         "last_seen_ns")},
        "temperature": _temp(v),
    }


def _temp(v):
    for src in ("ground", "aerial"):
        p = (getattr(v, "panel", None) or {}).get(src)
        if p and p.get("temperature"):
            t = dict(p["temperature"])
            t.update(source=src, stamp_ns=p["stamp_ns"])
            return t
    return None


def build_envelope(mgr, snapshot, stamp_ns, source, frame_flags, health, world_map, latency_ms=None, warnings=()):
    c = mgr.c
    targets = []
    for rec in snapshot:
        t = target_record(rec, stamp_ns)
        t["current_confirmation"]["window_s"] = c["window_s"]
        t["current_confirmation"]["required"] = c["min_independent"]
        targets.append(t)
    return {"schema": SCHEMA, "stamp_ns": int(stamp_ns), "source": source, "frame_id": "map",
            "frame_check": frame_flags, "stream_health": health, "world_map": world_map.info() if world_map else None,
            "warnings": list(warnings), "target_count": len(targets), "targets": targets,
            "latency_ms": latency_ms, "motion_authorized": False}


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def to_json(env, **kw):
    return json.dumps(env, cls=_Enc, allow_nan=False, **kw)
