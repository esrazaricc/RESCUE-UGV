#!/usr/bin/env python3
"""V9 Sahra R18 hedef koordinati JSON'u (Esra V9 madde 3).

R18 gorev girdisi (Sahra, r18_nav/ARAYUZ_R18.md, 16.12.2026; /rescue/r18/task):
  task_id (str, benzersiz, '/' icermez), target_id (str), target_xy_map [x, y] (map, m),
  target_uncertainty (1 sigma m, 0 < s <= 1; varsayilan 0.10), observation_range (2.08-2.27 m; varsayilan 2.175),
  deadline (epoch s | null), map_stamp (ns | null), session_id (str)
Bu modul gorevi ALGILAMA ciktisindan (hava taramasi, aerial_survey.py) uretir; gercek kazazede konumu girdi degildir.

Kurallar (esik degistirmez, belirsizligi kucultmez):
  * Yalniz AERIAL_CONFIRMED kazazedeler (>= 2 bagimsiz hava karesi, >= 1 RGB+termal).
  * World->Map donusumu yoksa gorev yok. Dogrulanmamissa (registration_validated=false) varsayilan olarak gorev yok
    (require_validated_world_map=True); gorev yoneticisi bunu bilerek kapatabilir, o zaman adayda uyari kalir.
  * target_uncertainty = yatay 1 sigma (en buyuk ozdeger), YUKARI yuvarlanir (cm). R18 siniri 1.0 m'yi asarsa
    gorev URETILMEZ (kirpilmaz): TARGET_UNCERTAINTY_ABOVE_R18_LIMIT.
  * Raporlanmis kazazedeye yeni gorev yok.
Gorev JSON'u yalniz R18 alanlarini tasir (Sahra'nin dogrulayicisi ek alan istemez); gerekce ve algilama baglami ayri
'candidate' kaydindadir. motion_authorized her zaman false (aday kaydinda).
"""
import json
import math

R18_OBSERVATION_BAND_M = (2.05, 2.30)        # Sahra r18_executor.OBSERVATION_BAND_M (Supervisor bandi)
R18_DEFAULT_OBSERVATION_RANGE_M = 2.175      # Sahra varsayilani
R18_MAX_UNCERTAINTY_M = 1.0
TASK_FIELDS = ("task_id", "target_id", "target_xy_map", "target_uncertainty", "observation_range", "deadline",
               "map_stamp", "session_id")


def validate_task(t):
    """Sahra'nin r18_executor.validate_task fonksiyonunun birebir kopyasi (uyumluluk denetimi icin; kaynak:
    SAHRA_R18_NAV_20261216.zip r18_nav/r18_executor.py). Sahra'nin modulu bulunursa testler onu da calistirir."""
    if not isinstance(t, dict):
        return 'TASK_NOT_OBJECT'
    for k in ('task_id', 'target_id', 'target_xy_map', 'session_id'):
        if k not in t:
            return f'MISSING_{k.upper()}'
    if not isinstance(t['task_id'], str) or not t['task_id'] or '/' in t['task_id']:
        return 'INVALID_TASK_ID'
    xy = t['target_xy_map']
    if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy)):
        return 'INVALID_TARGET_XY'
    u = t.get('target_uncertainty', 0.10)
    if not (isinstance(u, (int, float)) and 0 < u <= 1.0):
        return 'INVALID_TARGET_UNCERTAINTY'
    r = t.get('observation_range', 2.175)
    if not (isinstance(r, (int, float)) and R18_OBSERVATION_BAND_M[0] + 0.03 <= r <= R18_OBSERVATION_BAND_M[1] - 0.03):
        return 'OBSERVATION_RANGE_OUTSIDE_SUPERVISOR_BAND'
    return None


def _ceil_cm(x):
    return math.ceil(float(x) * 100.0 - 1e-9) / 100.0


class R18TaskBuilder:
    def __init__(self, session_id, observation_range=R18_DEFAULT_OBSERVATION_RANGE_M, deadline=None, map_stamp=None,
                 require_validated_world_map=True):
        if not isinstance(session_id, str) or not session_id or "/" in session_id:
            raise ValueError("session_id: bos olmayan, '/' icermeyen str")
        self.session_id = session_id
        self.observation_range = float(observation_range)
        self.deadline = deadline
        self.map_stamp = map_stamp
        self.require_validated = bool(require_validated_world_map)
        self.seq = 0
        self.issued = {}                 # victim_id -> son task_id

    def candidate(self, victim, world_map, stamp_ns):
        """-> (task | None, candidate kaydi). victim: target_manager.Victim (survey dolu olmali)."""
        rec = getattr(victim, "survey", None)
        reasons = []
        if rec is None:
            reasons.append("NO_AERIAL_SURVEY_RECORD")
        elif rec["status"] != "AERIAL_CONFIRMED":
            reasons.append("AERIAL_NOT_CONFIRMED")
        if world_map is None or not world_map.available:
            reasons.append("WORLD_MAP_TRANSFORM_UNAVAILABLE")
        elif not world_map.validated:
            if self.require_validated:
                reasons.append("WORLD_MAP_NOT_VALIDATED")
        if getattr(victim, "reported", False):
            reasons.append("ALREADY_REPORTED")
        sigma = None if rec is None else float(rec["sigma_h_m"])
        unc = None
        if sigma is not None:
            unc = max(_ceil_cm(sigma), 0.01)
            if unc > R18_MAX_UNCERTAINTY_M:
                reasons.append("TARGET_UNCERTAINTY_ABOVE_R18_LIMIT")
        xy = None if rec is None else rec["map_xy"]
        if xy is not None and not all(math.isfinite(v) for v in xy):
            reasons.append("TARGET_XY_NOT_FINITE")
        task = None
        if not reasons:
            self.seq += 1
            task = {"task_id": f"{self.session_id}-{victim.id}-{self.seq:03d}", "target_id": victim.id,
                    "target_xy_map": [round(float(xy[0]), 3), round(float(xy[1]), 3)],
                    "target_uncertainty": unc, "observation_range": self.observation_range,
                    "deadline": self.deadline, "map_stamp": self.map_stamp, "session_id": self.session_id}
            err = validate_task(task)
            if err is not None:                      # olmamali; olursa gorev verilmez
                reasons.append("R18_VALIDATION_" + err)
                task = None
            else:
                self.issued[victim.id] = task["task_id"]
        warn = []
        if world_map is not None and world_map.available and not world_map.validated and not self.require_validated:
            warn.append("WORLD_MAP_NOT_VALIDATED_ACCEPTED_BY_TASK_MANAGER")
        cand = {"victim_id": victim.id, "stamp_ns": int(stamp_ns), "sendable": task is not None,
                "reasons": reasons, "warnings": warn, "task": task,
                "perception": None if rec is None else {
                    "survey_status": rec["status"], "sigma_h_m": rec["sigma_h_m"],
                    "sigma_components_m": rec.get("sigma_components_m"),
                    "aerial_observations": rec["aerial_observations"],
                    "aerial_rgb_thermal_observations": rec["aerial_rgb_thermal_observations"],
                    "detection_confidence_max": rec["detection_confidence_max"], "world_xy": rec["world_xy"]},
                "world_map": None if world_map is None else world_map.info(),
                "motion_authorized": False}
        return task, cand

    def build_all(self, mgr, stamp_ns):
        tasks, cands = [], []
        for v in sorted(mgr.victims, key=lambda x: x.id):
            if getattr(v, "survey", None) is None:
                continue
            t, c = self.candidate(v, mgr.world_map, stamp_ns)
            cands.append(c)
            if t is not None:
                tasks.append(t)
        return tasks, cands


def to_json(obj, **kw):
    return json.dumps(obj, allow_nan=False, **kw)
