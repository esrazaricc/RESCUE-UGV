#!/usr/bin/env python3
"""VLA hedef secimi icin ornek JSON (Esra, V9.1 sonrasi madde 4).

Algilama ciktilarini (panel result.json + varis dogrulamalari + R18 gorevleri + World->Map durumu) VLA gorev
yoneticisinin hedef secimine verilecek tek bir listeye cevirir. Karar VERMEZ ve hareket izni vermez
(motion_authorized=false). `suggested_action` yalniz algilama durumunun kisa adidir; secim VLA'nindir.
Konum referansi: geometrik govde merkezi (hava ve kara ayni referans; map cercevesi).

  python3 vla_hedef_ornek.py --panel PANEL/result.json [--verifications V.json] [--tasks T.json]
                             [--world-map WM.json] --out ornek.json --scenario "ad"
"""
import argparse
import json
from pathlib import Path

SCHEMA = "rescue_vla_target_candidates_v1"
ACTION = {   # algilama durumu -> kisa eylem adi (oneri; karar VLA/gorev yoneticisinde)
    "SAME_VICTIM_VERIFIED": "REPORT_VERIFIED",
    "AMBIGUOUS": "HOLD_AMBIGUOUS_IDENTITY",
    "NOT_CURRENTLY_CONFIRMED": "REOBSERVE",
    "MODALITY_MISSING": "REOBSERVE",
    "NOT_OBSERVED_BY_GROUND": "REOBSERVE",
    "POSITION_INCONSISTENT": "HOLD_POSITION_INCONSISTENT",
}


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def build(panel, verifs=(), tasks=(), world_map=None, scenario=""):
    ver = {}
    for v in verifs:                                  # hedef basina son dogrulama (dogrulandiysa o kalir)
        tid = v.get("victim_id") or v.get("target_id")
        if tid is None:
            continue
        if ver.get(tid, {}).get("status") == "SAME_VICTIM_VERIFIED":
            continue
        ver[tid] = v
    task_by = {t["target_id"]: t for t in tasks}
    out = []
    rows = [dict(v, _confirmed=True) for v in panel.get("victims", [])] + \
           [dict(v, _confirmed=False) for v in panel.get("unconfirmed_candidates", [])]
    for v in rows:
        vid = v["victim_id"]
        vr = ver.get(vid) or {}
        status = vr.get("status") or v.get("arrival_verification")
        aer = v.get("aerial_survey") or {}
        t = task_by.get(vid)
        temp = v.get("temperature") or {}
        eligible, why = True, []
        if not v["_confirmed"]:
            eligible, why = False, ["NOT_CONFIRMED_BY_AERIAL_SURVEY_OR_GROUND"]
        elif v.get("map_xy") is None:
            eligible, why = False, ["NO_MAP_POSITION"]
        if v.get("reported") or status == "SAME_VICTIM_VERIFIED":
            eligible, why = False, ["ALREADY_VERIFIED_AND_REPORTED"]
        if status == "AMBIGUOUS":
            eligible, why = False, ["AMBIGUOUS_IDENTITY_MULTI_PERSON"]
        if t is None and eligible and v["_confirmed"]:
            why.append("NO_R18_TASK_YET")
        action = "NOT_ELIGIBLE" if not v["_confirmed"] else (
            ACTION.get(status, "VISIT_AND_VERIFY" if t is not None else "WAIT_FOR_TASK"))
        if v.get("reported"):
            action = "REPORT_VERIFIED"
        hint = vr.get("reobserve_hint")
        if hint and hint.get("kind") == "ALTERNATIVE_VIEW":
            action = "REOBSERVE_ALTERNATIVE_VIEW"
        out.append({
            "target_id": vid,
            "map_xy": v.get("map_xy"), "world_xy": v.get("world_xy"), "frame_id": "map",
            "center_reference": "geometric_body_center",
            "position_sigma_m": v.get("sigma_h_m"),
            "position_source": v.get("position_source"),
            "aerial": {"status": aer.get("status"), "map_xy": aer.get("map_xy"), "sigma_h_m": aer.get("sigma_h_m"),
                       "observations": aer.get("aerial_observations"),
                       "detection_confidence_max": aer.get("detection_confidence_max")},
            "ground": {"track_ids": v.get("ground_track_ids", []),
                       "current_confirmation": v.get("current_confirmation"),
                       "historical_confirmation": v.get("historical_confirmation"),
                       "xy_map": vr.get("ground_xy_map"),
                       "aerial_ground_distance_m": (vr.get("same_victim") or {}).get("dist_m"),
                       "sensors_in_window": (vr.get("window") or {}).get("sensors")},
            "thermal": {"median_c": temp.get("human_band_median_c"), "max_c": temp.get("bbox_max_c"),
                        "source": temp.get("source")},
            "detection_confidence": _r(v.get("detection_confidence")),
            "confidence_score": _r(v.get("confidence_score")),
            "tracking_status": v.get("tracking_status"),
            "verification": {"status": status, "reasons": vr.get("reasons"),
                             "reobserve_hint": hint, "multi_person_evidence": vr.get("multi_person_evidence")},
            "r18_task": t,
            "reported": bool(v.get("reported")),
            "eligible_for_visit": eligible, "eligibility_reasons": why,
            "suggested_action": action,
            "images": v.get("images"),
        })
    wm = panel.get("world_map") or {}
    rc = world_map or {}                                   # WorldMapConsistency.summary() (world_map_check.json)
    rc = rc.get("runtime_consistency", rc) if isinstance(rc, dict) else {}
    return {"schema": SCHEMA, "scenario": scenario, "stamp_ns": panel.get("stamp_ns"), "frame_id": "map",
            "motion_authorized": False,
            "world_map": {"validation_status": wm.get("validation_status"),
                          "runtime_consistency": rc.get("status"),
                          "common_offset": rc.get("common_offset")},
            "target_count": len(out),
            "eligible_target_ids": [t["target_id"] for t in out if t["eligible_for_visit"]],
            "targets": out,
            "note": ("Karar ve hareket izni VLA gorev yoneticisi + Supervisor'dadir. Hava konumu navigasyon hedefidir; "
                     "dogrulama yalniz kara robotunun guncel RGB+termal+derinlik kanitiyla yapilir.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--verifications", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--world-map", default="")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ld = lambda f: json.loads(Path(f).read_text()) if f else None  # noqa: E731
    panel = ld(a.panel)
    verifs = ld(a.verifications) or []
    tasks = ld(a.tasks) or []
    if isinstance(tasks, dict):
        tasks = tasks.get("tasks", [])
    res = build(panel, verifs, tasks, ld(a.world_map), a.scenario)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False))
    print(a.out, res["target_count"], "hedef, uygun:", res["eligible_target_ids"])


if __name__ == "__main__":
    main()
