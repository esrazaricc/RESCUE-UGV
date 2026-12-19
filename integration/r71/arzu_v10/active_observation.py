#!/usr/bin/env python3
"""V7 aktif gozlem penceresi (Esra 16.12.2026 istegi, madde 2).

Robot hedef yonune dondugunde window_s (2 s) suren bir gozlem penceresi acilir. Pencere, takipcinin (TrackedGroundRuntime)
her kare ciktisini okur; takip, dogrulama esikleri ve hareket guvenligi DEGISMEZ. Durumlar:
  NO_EVIDENCE                  pencerede hicbir hedef (ipucu verildiyse ipucu kapisindaki hedef) gozlenmedi
  THERMAL_CANDIDATE            yalniz termal (+derinlik) gozlem; RGB destegi yok
  RGB_THERMAL_CANDIDATE        RGB + termal gozlem var; dogrulama olcutleri saglanmadi ve yeni gozlem cozmeyecek
                               (ornek: tam gorundugu halde insan boyutuna uymuyor)
  MULTI_OBSERVATION_CONFIRMED  hedefin dogrulama duzeyi (evidence_level) takipcinin mevcut cok gozlemli dogrulamasini (min gozlem, RGB+termal, sure,
                               bakis acisi/kamera yer degistirmesi, insan boyutu) geciyor, kimligi STABLE ve pencerede
                               en az bir BAGIMSIZ RGB+termal gozlemle yeniden goruldu
  REOBSERVATION_REQUIRED       kanit var ama dogrulanmadi ve eksik, yeni/farkli bakisla giderilebilir (bakis acisi
                               degisimi yok, bagimsiz gozlem az, kimlik belirsiz, kismi gorunumde merkez belirsiz),
                               ya da pencerede hic bagimsiz kare gelmedi (tum kareler tekrar / donmus sensor)
Bagimsiz gozlem: takipcinin yeni gozlem saydigi kare (tracking.duplicate_frame = false). Ayni zaman damgali kare, ayni
ham icerikli kare (duran robotta tekrar) ve donmus sensor karesi bagimsiz gozlem SAYILMAZ; sayilari ayrica raporlanir.
Pencere bitmeden durum on degerlendirmedir (window_complete = false). Hareket komutu uretmez (motion_authorized false).
"""
import math

import numpy as np

SCHEMA = "rescue_active_observation_v7"
STATES = ("NO_EVIDENCE", "THERMAL_CANDIDATE", "RGB_THERMAL_CANDIDATE", "MULTI_OBSERVATION_CONFIRMED",
          "REOBSERVATION_REQUIRED")
DEFAULTS = {"window_s": 2.0, "min_independent_frames": 1, "min_independent_target_observations": 2,
            "hint_gate_chi2": 5.991, "hint_euclid_limit_m": 1.0,
            "reobservable_criteria": ["min_observations", "min_rgb_thermal_observations", "min_time_span_s",
                                      "viewpoint_change"]}


def _xy_cov_odom(t):
    b = ((t.get("position") or {}).get("estimated_center") or {}).get("odom")
    if not b or b.get("xyz_m") is None or b.get("covariance_m2") is None:
        return None, None
    return np.asarray(b["xyz_m"][:2], float), np.asarray(b["covariance_m2"], float)[:2, :2]


class ActiveObservationWindow:
    """Tek pencere. start() ile acilir, her kare ciktisi update() ile verilir, sonuc update()'in donusudur."""

    def __init__(self, cfg=None):
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.active = False
        self.result = None

    def start(self, stamp_ns, hint_xy_odom=None, hint_cov_xy=None, hint_source=None):
        """hint_xy_odom: beklenen hedef konumu (odom; ornek: hava adayinin map konumu T_odom_map ile), istege bagli."""
        self.active = True
        self.t0 = int(stamp_ns)
        self.hint = None if hint_xy_odom is None else (np.asarray(hint_xy_odom, float)[:2],
                                                       np.zeros((2, 2)) if hint_cov_xy is None
                                                       else np.asarray(hint_cov_xy, float)[:2, :2], hint_source)
        self.frames = 0
        self.independent = 0
        self.repeats = {"same_sensor_stamps": 0, "same_sensor_content": 0, "frozen_sensor": 0, "out_of_order": 0}
        self.per_target = {}          # id -> {"rgb_thermal": n, "thermal_only": n, "rgb_only": n, "depth": n, "last": t}
        self.last_stamp = None
        self.result = None

    def _hint_ok(self, t):
        if self.hint is None:
            return True, None
        p, C = _xy_cov_odom(t)
        if p is None:
            return False, None
        q, Ch, _ = self.hint
        e = p - q
        S = C + Ch
        try:
            d2 = float(e @ np.linalg.solve(S, e))
        except np.linalg.LinAlgError:
            return False, None
        eu = float(np.linalg.norm(e))
        return bool(d2 <= self.c["hint_gate_chi2"] and eu <= self.c["hint_euclid_limit_m"]), {
            "mahalanobis_d2": round(d2, 3), "euclidean_m": round(eu, 3)}

    def update(self, out):
        if not self.active:
            return None
        tr = out.get("tracking") or {}
        stamp = int(out["stamp_ns"])
        if stamp < self.t0:
            return self.result
        self.frames += 1
        dup = bool(tr.get("duplicate_frame"))
        if tr.get("out_of_order_frame"):
            self.repeats["out_of_order"] += 1
        elif dup:
            if tr.get("content_repeat") == "FROZEN_SENSOR":
                self.repeats["frozen_sensor"] += 1
            else:
                self.repeats[tr.get("duplicate_reason") or "same_sensor_content"] += 1
        else:
            self.independent += 1
            for t in out.get("targets", []):
                if not t.get("observed_this_frame"):
                    continue
                s = set((t.get("image") or {}).get("sensors") or [])
                r = self.per_target.setdefault(t["target_id"], {"rgb_thermal": 0, "thermal_only": 0, "rgb_only": 0,
                                                                "depth": 0})
                if "rgb" in s and "thermal" in s:
                    r["rgb_thermal"] += 1
                elif "thermal" in s:
                    r["thermal_only"] += 1
                elif "rgb" in s:
                    r["rgb_only"] += 1
                if "depth" in s:
                    r["depth"] += 1
        self.last_stamp = stamp
        elapsed = (stamp - self.t0) / 1e9
        complete = elapsed >= self.c["window_s"] - 1e-6
        self.result = self._decide(out, elapsed, complete)
        if complete:
            self.active = False
        return self.result

    def _decide(self, out, elapsed, complete):
        targets = {t["target_id"]: t for t in out.get("targets", [])}
        cands = []
        for tid, r in self.per_target.items():
            t = targets.get(tid)
            if t is None:                       # hedef birlestirildi: takma adlardan bul
                t = next((x for x in targets.values() if tid in ((x.get("report") or {}).get("aliases") or [])), None)
            if t is None:
                continue
            ok, hm = self._hint_ok(t)
            if not ok:
                continue
            lvl = 2 if r["rgb_thermal"] else (1 if r["thermal_only"] else 0)
            if lvl == 0:
                continue
            # dogrulama duzeyi (verification): duran robotta tekrar kareleri izi LOST_TEMPORARY yapabilir (1.5 s
            # bagimsiz gozlem yok); pencere ise bagimsiz gozlemi kendisi sayar
            conf = (t.get("evidence_level") or (t.get("verification") or {}).get("status")) == "MULTI_OBSERVATION_CONFIRMED"
            cands.append((conf, lvl, r["rgb_thermal"] + r["thermal_only"], t, r, hm))
        cands.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
        reasons = []
        win = {"start_stamp_ns": self.t0, "elapsed_s": round(elapsed, 3), "window_s": self.c["window_s"],
               "frames_received": self.frames, "independent_frames": self.independent,
               "repeated_frames": dict(self.repeats),
               "repeated_frames_total": int(sum(self.repeats.values()))}
        res = {"schema": SCHEMA, "window_complete": bool(complete), "window": win, "target_id": None,
               "report_key": None, "hint_used": self.hint is not None,
               "hint_source": self.hint[2] if self.hint else None, "hint_match": None,
               "evidence_in_window": None, "target_state": None, "verification_criteria": None,
               "other_observed_targets": [c[3]["target_id"] for c in cands[1:]],
               "motion_authorized": False}
        if not cands:
            if self.independent < self.c["min_independent_frames"]:
                status = "REOBSERVATION_REQUIRED" if complete else "NO_EVIDENCE"
                reasons.append("no_independent_frames_in_window")
            else:
                status = "NO_EVIDENCE"
                reasons.append("no_target_observed_in_window" if self.hint is None else "no_target_observed_near_hint")
            res.update(status=status, reasons=reasons, request_reobservation=status == "REOBSERVATION_REQUIRED")
            return res
        conf, lvl, n_obs, t, r, hm = cands[0]
        ver = t.get("verification") or {}
        crit = ver.get("criteria") or {}
        idn = (t.get("identity") or {}).get("status")
        occ = ((t.get("position") or {}).get("estimated_center") or {}).get("center_estimation") or {}
        alt = bool((occ.get("alternative_view") or {}).get("required"))
        res.update(target_id=t["target_id"], report_key=(t.get("report") or {}).get("report_key"), hint_match=hm,
                   evidence_in_window={"independent_target_observations": n_obs, "rgb_thermal": r["rgb_thermal"],
                                       "thermal_only": r["thermal_only"], "with_depth": r["depth"]},
                   target_state=t.get("state"), verification_criteria=crit)
        level = "RGB_THERMAL_CANDIDATE" if lvl == 2 else "THERMAL_CANDIDATE"
        size_bad = (t.get("size_check") or {}).get("status") == "TOO_SMALL_FOR_HUMAN"
        confirmed = bool(conf and r["rgb_thermal"] >= 1 and idn == "STABLE" and not size_bad)
        if confirmed:
            status = "MULTI_OBSERVATION_CONFIRMED"
        elif not complete:
            status = level
        else:
            missing = [k for k, v in crit.items() if not v]
            # insan boyutu olcutu yalniz hedef TOO_SMALL_FOR_HUMAN ise engelleyicidir; aksi halde (henuz yeterli tam
            # gorunum yok) yeni gozlemle giderilebilir
            reob = list(self.c["reobservable_criteria"]) + ([] if size_bad else ["full_view_human_size"])
            fixable = [k for k in missing if k in reob]
            if idn != "STABLE":
                reasons.append("identity_needs_verification")
            if alt:
                reasons.append("alternative_view_required_partial_visibility")
            if fixable:
                reasons += [f"criterion_not_met:{k}" for k in fixable]
            if n_obs < self.c["min_independent_target_observations"]:
                reasons.append("insufficient_independent_observations_in_window")
            blocking = [k for k in missing if k not in reob]
            if size_bad and "full_view_human_size" not in blocking:
                blocking.append("full_view_human_size")
            if blocking:
                reasons += [f"criterion_not_met:{k}" for k in blocking]
            if lvl == 1:
                status = "THERMAL_CANDIDATE"
                reasons.append("no_rgb_support")
            elif blocking:
                status = "RGB_THERMAL_CANDIDATE"     # yeniden gozlem cozmez (ornek: insan boyutuna uymuyor)
            elif reasons:
                status = "REOBSERVATION_REQUIRED"
            else:
                status = level
        res.update(status=status, reasons=reasons,
                   request_reobservation=bool(status == "REOBSERVATION_REQUIRED"
                                              or (complete and status in ("THERMAL_CANDIDATE",))))
        return res
