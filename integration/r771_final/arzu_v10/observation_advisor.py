#!/usr/bin/env python3
"""V8 aktif gozlem tavsiyesi (Esra 16.12.2026, madde 5).

Sahra'nin LOOK-AT modulu ve Esra'nin gorev yoneticisi icin ALGISAL oneri. Hiz, yon ya da hareket komutu uretmez;
navigasyon karari ust seviye gorev yoneticisi ve Supervisor'indir. Cikti yalniz bir etiket ve nedenlerdir.

Etiketler (oncelik sirasi):
  TARGET_LOST                      hedef kayboldu (LOST); konum kesin hedef degildir
  CURRENT_CONFIRMATION_SUFFICIENT  guncel pencerede dogrulanmis
  TARGET_OUT_OF_VIEW               konumu bilinen hedef kara kamerasinin gorus alani/menzili disinda
  ALTERNATIVE_VIEW_REQUIRED        merkez/gövde icin baska bakis acisi gerekli (V7 alternative_view.required)
  TARGET_PARTIALLY_OCCLUDED        hedef kismen ortulu
  OUTSIDE_RELIABLE_RANGE           guvenilir dogrulama mesafesinin disinda (V7: 4 m)
  REOBSERVE_TARGET                 hedefe yeniden bakilmali (gecmis dogrulama var ama guncel yok / yetersiz gozlem)
"""
RELIABLE_RANGE_M = 4.0        # V7 raporu: tum gorusler birlesik guvenilir algilama mesafesi

TAGS = ("TARGET_LOST", "CURRENT_CONFIRMATION_SUFFICIENT", "TARGET_OUT_OF_VIEW", "ALTERNATIVE_VIEW_REQUIRED",
        "TARGET_PARTIALLY_OCCLUDED", "OUTSIDE_RELIABLE_RANGE", "REOBSERVE_TARGET")


def advise(rec, mgr=None, reliable_range_m=RELIABLE_RANGE_M):
    v = rec["victim"]
    reasons = []
    if rec["status"] == "LOST":
        return "TARGET_LOST", ["not_seen_for_more_than_lost_after_s", "last_known_position_unverified"]
    if rec["current"]:
        return "CURRENT_CONFIRMATION_SUFFICIENT", ["independent_observations_in_current_window"]
    if rec.get("in_ground_view") is False:
        return "TARGET_OUT_OF_VIEW", ["predicted_position_outside_ground_camera_fov_or_range"]
    if v.alt_view:
        return "ALTERNATIVE_VIEW_REQUIRED", ["center_estimation_requests_alternative_view"]
    if v.occluded or v.partial or (v.vis_ratio is not None and v.vis_ratio < 0.7):
        return "TARGET_PARTIALLY_OCCLUDED", ["partial_or_occluded_view"]
    if v.range_m is not None and v.range_m > reliable_range_m:
        return "OUTSIDE_RELIABLE_RANGE", [f"range_{v.range_m:.1f}_m_gt_{reliable_range_m}_m"]
    if v.hist_confirmed:
        reasons.append("historical_confirmation_not_sufficient_for_current_decision")
    reasons.append("insufficient_independent_observations_in_current_window")
    return "REOBSERVE_TARGET", reasons
