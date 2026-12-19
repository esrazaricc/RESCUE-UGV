#!/usr/bin/env python3
"""V10 VLA gorev arayuzu: dis VLA kararlarini (EXPLORE, VERIFY, APPROACH, REPORT, STOP + hedef kimligi) alir, uygular,
sonuclari geri bildirir. Hedef SECMEZ (secim VLA'nin); yalniz karari dogrular ve ilgili alt sisteme iletir.

  in : /rescue/vla/decision            {"schema":"rescue_vla_decision_v1","decision_id","decision","target_id",
                                         "params":{...},"source":"..."}
       /rescue/vla/operator            {"cmd":"RESUME","reason":"..."}  (STOP sonrasi operator onayi)
  out: /rescue/vla/decision_ack        {"decision_id","accepted","reason","decision","target_id"}
       /rescue/vla/victims             rescue_vla_target_candidates_v1 (aday, koordinat, belirsizlik, dogrulama, gorev)
       /rescue/vla/mission_status      gorev durumu (1 Hz + her degisimde)
       /rescue/vla/events              EXPLORE_STARTED/DONE, R18_TASK_SENT, R18_STATUS, ARRIVED (+ yeni kara
                                       gozlemleri), VERIFICATION_RESULT, REPORTED, NAVIGATION_FAILED, STOPPED, RESUMED
       /rescue/vla/reports             REPORT ciktisi (dogrulanmis kazazede)
  Alt sistemler:
       Sahra guvenli navigasyon: /rescue/r18/task (ARAYUZ_R18 bolum 1) ve /rescue/r18/status; iptal /rescue/r18/cancel
       Algilama: /rescue/perception/victims, r18_candidates, arrival_verification, verify_request, mark_reported,
                 /rescue/perception_v9
       Hava araci: /rescue/vla/aerial_cmd, /rescue/vla/aerial_status

Kurallar: Bu dugum hiz yayinlamaz ve hicbir guvenlik kilidine / Watchdog'a / STOP mekanizmasina dokunmaz; tum
ciktilarda motion_authorized=false. STOP sonrasi yeni hareket karari operator RESUME'una kadar reddedilir (Sahra R18
STOPPED -> OPERATOR_REVIEW kuraliyla ayni).
REPORT kurali: hedef bu ziyarette (son APPROACH ya da VERIFY baslangicindan beri) algilamadan SAME_VICTIM_VERIFIED
almis ve sonrasinda celisen sonuc (POSITION_INCONSISTENT, AMBIGUOUS, MODALITY_MISSING) gelmemis olmali.
NOT_OBSERVED_BY_GROUND / NOT_CURRENTLY_CONFIRMED "yeni kanit yok" demektir, dogrulamayi silmez: algilama duragan robotun
ayni sensor icerigini bagimsiz gozlem saymaz (V6.1 kurali, degistirilmedi); gecerli kara dogrulamasi varista uretilir.
"""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_targets  # noqa: E402

DECISIONS = ("EXPLORE", "VERIFY", "APPROACH", "REPORT", "STOP")
NEED_TARGET = ("VERIFY", "APPROACH", "REPORT")
R18_TERMINAL_OK = ("ARRIVED", "TARGET_CONFIRMED")
R18_TERMINAL_FAIL = ("BLOCKED", "STOPPED", "FAILED", "REJECTED", "REPLAN_REQUIRED")
CONTRADICTING = ("POSITION_INCONSISTENT", "AMBIGUOUS", "MODALITY_MISSING", "UNKNOWN_TARGET", "NO_TARGET_POSITION")
NO_NEW_EVIDENCE = ("NOT_OBSERVED_BY_GROUND", "NOT_CURRENTLY_CONFIRMED")


class Manager(Node):
    def __init__(self, log_dir, session_id):
        super().__init__("vla_mission_manager", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.session = session_id
        self.log = open(Path(log_dir) / "vla_io.jsonl", "a") if log_dir else None
        self.lock = threading.RLock()
        self.state, self.active, self.task = "IDLE", None, None
        self.decisions_seen, self.n_tasks = set(), 0
        self.panel, self.cand_tasks, self.verifs, self.r18_log = None, {}, [], []
        self.aerial, self.envs = None, []
        self.mission = {}                          # target_id -> {"approach_attempts","last_r18","verified","reported"}
        self.verify_job = None
        self.merged = {}                           # algilamanin birlestirdigi kimlik -> korunan kimlik (MERGED)
        P = lambda t: self.create_publisher(String, t, 10)  # noqa: E731
        self.pub = {k: P(t) for k, t in {
            "ack": "/rescue/vla/decision_ack", "victims": "/rescue/vla/victims", "status": "/rescue/vla/mission_status",
            "events": "/rescue/vla/events", "reports": "/rescue/vla/reports", "r18_task": "/rescue/r18/task",
            "r18_cancel": "/rescue/r18/cancel", "verify": "/rescue/perception/verify_request",
            "mark": "/rescue/perception/mark_reported", "aerial": "/rescue/vla/aerial_cmd"}.items()}
        S = lambda t, f: self.create_subscription(String, t, lambda m: self._safe(f, m), 10)  # noqa: E731
        S("/rescue/vla/decision", self._decision)
        S("/rescue/vla/operator", self._operator)
        S("/rescue/perception/victims", self._victims)
        S("/rescue/perception/r18_candidates", self._cands)
        S("/rescue/perception/arrival_verification", self._verif)
        S("/rescue/r18/status", self._r18)
        S("/rescue/vla/aerial_status", self._aerial)
        S("/rescue/perception_v9", self._env)
        self.create_timer(1.0, self._tick)
        self.get_logger().info("VLA_MISSION_MANAGER_READY")

    # ------------------------------------------------------------------ yardimcilar
    def now_ns(self):
        return self.get_clock().now().nanoseconds

    def out(self, key, d):
        d = dict(d, motion_authorized=False)
        s = json.dumps(d, allow_nan=False, default=float)
        self.pub[key].publish(String(data=s))
        if self.log and key not in ("victims", "status"):
            self.log.write(json.dumps({"t_ns": self.now_ns(), "dir": "out", "topic": key, "msg": d}) + "\n")
            self.log.flush()

    def event(self, kind, **kw):
        self.out("events", dict(kw, event=kind, stamp_ns=self.now_ns(), session_id=self.session))

    def _safe(self, f, m):
        try:
            d = json.loads(m.data)
        except (ValueError, TypeError):
            d = None
        try:
            f(d)
        except Exception as e:
            self.get_logger().error(f"{f.__name__}: {type(e).__name__}: {e}")

    def set_state(self, st, active=None):
        with self.lock:
            changed = (st, active) != (self.state, self.active)
            self.state, self.active = st, active
        if changed:
            self._status()

    def mrec(self, tid):
        return self.mission.setdefault(tid, {"approach_attempts": 0, "last_r18": None, "verified": False,
                                             "reported": False, "last_verification": None,
                                             "visit_since_ns": None, "visit_verified": False,
                                             "visit_contradicted_by": None})

    def victim(self, tid):
        if not self.panel:
            return None
        for v in self.panel.get("victims", []) + self.panel.get("unconfirmed_candidates", []):
            if v.get("victim_id") == tid:
                return v
        return None

    def targets_json(self):
        if self.panel is None:
            return None
        res = vla_targets.build(self.panel, self.verifs, list(self.cand_tasks.values()), None, "canli")
        for t in res["targets"]:
            t["mission"] = self.mission.get(t["target_id"])
        res.update(mission_state=self.state, active_target=self.active, session_id=self.session,
                   source="perception_runtime V10 (V9.2 algilama, degistirilmedi)")
        return res

    # ------------------------------------------------------------------ girdiler
    def _victims(self, d):
        if d:
            self.panel = d
            for v in d.get("victims", []):
                if v.get("reported"):
                    self.mrec(v["victim_id"])["reported"] = True

    def _cands(self, d):
        for t in (d or {}).get("tasks", []):
            self.cand_tasks[t["target_id"]] = t

    def _aerial(self, d):
        if not d:
            return
        prev, self.aerial = self.aerial, d
        if prev and prev.get("state") == "EXPLORING" and d.get("state") == "HOLDING":
            self.event("EXPLORE_DONE", sweep_id=d.get("sweep_id"))

    def _env(self, d):
        if not d or d.get("source") != "ground" or self.active is None:
            return
        for t in d.get("targets", []):
            if t.get("target_id") != self.active:
                continue
            g = t["sensor_support"]["ground"]
            self.envs.append({"stamp_ns": d.get("stamp_ns"), "seen_now": g.get("last_ns") == d.get("stamp_ns"),
                              "rgb": g.get("rgb"), "thermal": g.get("thermal"), "depth": g.get("depth"),
                              "map_xy": t.get("map_xy"), "sigma_h_m": (t.get("position_uncertainty") or {}).get("sigma_h_m"),
                              "rgb_thermal_obs": t["current_confirmation"]["rgb_thermal_observations"],
                              "independent_obs": t["current_confirmation"]["independent_observations"],
                              "detection_confidence": t.get("detection_confidence"),
                              "visible_body_ratio": t.get("visible_body_ratio")})
            del self.envs[:-400]

    def ground_summary(self, since_ns):
        e = [x for x in self.envs if (x["stamp_ns"] or 0) >= since_ns]
        seen = [x for x in e if x["seen_now"]]
        last = seen[-1] if seen else None
        return {"frames": len(e), "frames_target_seen": len(seen),
                "rgb_seen": any(x["rgb"] for x in seen), "thermal_seen": any(x["thermal"] for x in seen),
                "depth_seen": any(x["depth"] for x in seen),
                "max_rgb_thermal_obs": max([x["rgb_thermal_obs"] for x in seen] or [0]),
                "max_independent_obs": max([x["independent_obs"] for x in seen] or [0]),
                "max_detection_confidence": max([x["detection_confidence"] or 0 for x in seen] or [0]),
                "visible_body_ratio_max": max([x["visible_body_ratio"] or 0 for x in seen] or [0]),
                "last_map_xy": None if last is None else last["map_xy"],
                "last_sigma_h_m": None if last is None else last["sigma_h_m"]}

    def _verif(self, d):
        if not d:
            return
        tid = d.get("target_id") or d.get("victim_id")
        vid = d.get("victim_id")
        if vid and vid != tid:                     # aday algilamada baska kimlikle birlesti: ayni ziyaret ona aktarilir
            self.merged[tid] = vid
            rv, rt = self.mrec(vid), self.mrec(tid)
            if rt["visit_since_ns"] is not None:
                rv["visit_since_ns"] = rt["visit_since_ns"]
            self._apply_verif(vid, d)
            self.event("TARGET_MERGED", target_id=tid, merged_into=vid, verification_status=d.get("status"))
        self.verifs.append(d)
        del self.verifs[:-200]
        self._apply_verif(tid, d)
        job = self.verify_job
        if job and job["target_id"] == tid:
            job["results"].append(d)

    def _apply_verif(self, tid, d):
        r = self.mrec(tid)
        st = d.get("status")
        r["last_verification"] = st
        if r["visit_since_ns"] is not None and (d.get("stamp_ns") or 0) >= r["visit_since_ns"]:
            if st == "SAME_VICTIM_VERIFIED":
                r["visit_verified"], r["visit_contradicted_by"], r["verified"] = True, None, True
            elif st in CONTRADICTING:
                r["visit_verified"], r["visit_contradicted_by"] = False, st

    def _r18(self, d):
        if not d or self.task is None or d.get("task_id") != self.task["task_id"]:
            return
        st = d.get("status")
        tid = self.task["target_id"]
        self.mrec(tid)["last_r18"] = st
        self.r18_log.append(d)
        self.event("R18_STATUS", target_id=tid, task_id=d.get("task_id"), status=st, reason=d.get("reason"),
                   next_action=d.get("next_action"), navigation_result=d.get("navigation_result"),
                   metrics=d.get("metrics"), robot_pose=d.get("robot_pose"))
        if st in R18_TERMINAL_OK:
            task, self.task = self.task, None
            self.set_state("ARRIVED", tid)
            threading.Thread(target=self._after_arrival, args=(tid, task, d), daemon=True).start()
        elif st in R18_TERMINAL_FAIL:
            self.task = None
            self.event("NAVIGATION_FAILED", target_id=tid, status=st, reason=d.get("reason"),
                       next_action=d.get("next_action"))
            if st == "STOPPED" and self.state != "STOPPED":
                self.set_state("STOPPED", tid)          # Sahra: STOPPED -> OPERATOR_REVIEW, otomatik hareket yok
                self.event("STOPPED", reason=f"R18_{d.get('reason')}", requires="OPERATOR_RESUME")
            elif self.state != "STOPPED":
                self.set_state("IDLE", None)

    def _after_arrival(self, tid, task, st):
        """Variş: yeni kara gozlemleri (gozlem penceresi) + algilamanin varis dogrulamasi gorev yoneticisine aktarilir.
        Algilama dugumu R18 ARRIVED durumunda dogrulamayi kendisi yapar (V9); burada sonucu beklenir ve iletilir."""
        t0 = self.now_ns()
        time.sleep(6.0)
        res = [v for v in self.verifs if (v.get("target_id") or v.get("victim_id")) == tid
               and (v.get("stamp_ns") or 0) >= t0 - int(2e9)]
        self.event("ARRIVED", target_id=tid, task_id=task["task_id"], r18_status=st.get("status"),
                   navigation_result=st.get("navigation_result"), metrics=st.get("metrics"),
                   ground_observation=self.ground_summary(t0 - int(2e9)),
                   arrival_verification=res[-1] if res else None, merged_into=self.merged.get(tid))
        if self.state == "ARRIVED":
            self.set_state("IDLE", tid)

    # ------------------------------------------------------------------ kararlar
    def _decision(self, d):
        if self.log:
            self.log.write(json.dumps({"t_ns": self.now_ns(), "dir": "in", "topic": "decision", "msg": d}) + "\n")
            self.log.flush()
        why = self._check(d)
        ack = {"decision_id": (d or {}).get("decision_id"), "decision": (d or {}).get("decision"),
               "target_id": (d or {}).get("target_id"), "source": (d or {}).get("source"),
               "accepted": why is None, "reason": why, "mission_state": self.state, "stamp_ns": self.now_ns()}
        if why is None:
            self.decisions_seen.add(d["decision_id"])
            ack["result"] = getattr(self, "_do_" + d["decision"].lower())(d)
        self.out("ack", ack)
        self._status()

    def _check(self, d):
        if not isinstance(d, dict):
            return "INVALID_JSON"
        if d.get("decision") not in DECISIONS:
            return "UNKNOWN_DECISION"
        if not d.get("decision_id"):
            return "MISSING_DECISION_ID"
        if d["decision_id"] in self.decisions_seen:
            return "DECISION_ID_ALREADY_USED"
        k, tid = d["decision"], d.get("target_id")
        if k in NEED_TARGET and not tid:
            return "MISSING_TARGET_ID"
        if k == "STOP":
            return None
        if self.state == "STOPPED":
            return "STOPPED_OPERATOR_RESUME_REQUIRED"
        if k in NEED_TARGET:
            v = self.victim(tid)
            if v is None:
                return f"TARGET_MERGED_INTO_{self.merged[tid]}" if tid in self.merged else "UNKNOWN_TARGET_ID"
            if k == "APPROACH":
                if self.state in ("NAVIGATING", "ARRIVED", "VERIFYING"):
                    return f"BUSY_{self.state}_{self.active}"
                if v.get("reported") or self.mrec(tid)["reported"]:
                    return "TARGET_ALREADY_REPORTED"
                if v.get("map_xy") is None:
                    return "TARGET_HAS_NO_MAP_POSITION"
                wm = (self.panel or {}).get("world_map") or {}
                if wm.get("validation_status") != "VALIDATED":
                    return "WORLD_MAP_NOT_VALIDATED"
            if k == "VERIFY" and self.state in ("NAVIGATING", "VERIFYING"):
                return f"BUSY_{self.state}_{self.active}"
            if k == "REPORT":
                if self.mrec(tid)["reported"] or v.get("reported"):
                    return "TARGET_ALREADY_REPORTED"
                if not self.mrec(tid)["visit_verified"]:
                    return "TARGET_NOT_VERIFIED"
        return None

    def _do_explore(self, d):
        p = d.get("params") or {}
        cmd = {"cmd": "EXPLORE"}
        for k in ("lanes", "alt", "speed"):
            if p.get(k) is not None:
                cmd[k] = p[k]
        self.out("aerial", cmd)
        if self.state == "IDLE":
            self.set_state("EXPLORING", None)
        self.event("EXPLORE_STARTED", decision_id=d["decision_id"], aerial_cmd=cmd)
        return {"aerial_cmd": cmd}

    def _do_approach(self, d):
        tid = d["target_id"]
        v = self.victim(tid)
        base = self.cand_tasks.get(tid)
        p = d.get("params") or {}
        self.n_tasks += 1
        r = self.mrec(tid)
        r["approach_attempts"] += 1
        r["visit_since_ns"], r["visit_verified"], r["visit_contradicted_by"] = self.now_ns(), False, None
        if base is not None:                      # algilamanin R18 gorevi (hava taramasi konumu + belirsizlik)
            xy, sig, src = base["target_xy_map"], base["target_uncertainty"], "perception_r18_task"
        else:                                     # algilamanin guncel konumu (kara ya da hava)
            xy, sig, src = v["map_xy"], v.get("sigma_h_m") or 0.5, "perception_victim_list"
        sig = float(sig)
        task = {"task_id": f"vla-{self.session}-{tid}-{self.n_tasks:03d}", "target_id": tid,
                "target_xy_map": [round(float(xy[0]), 3), round(float(xy[1]), 3)],
                "target_uncertainty": round(min(max(sig, 1e-3), 1.0), 3),
                "observation_range": float(p.get("observation_range", (base or {}).get("observation_range", 2.175))),
                "deadline": p.get("deadline"), "map_stamp": (base or {}).get("map_stamp"),
                "session_id": self.session}
        self.task = task
        self.set_state("NAVIGATING", tid)
        self.out("r18_task", task)
        self.event("R18_TASK_SENT", target_id=tid, task=task, position_source=src,
                   uncertainty_clipped=sig > 1.0, attempt=r["approach_attempts"])
        return {"r18_task": task}

    def _do_verify(self, d):
        tid = d["target_id"]
        dwell = float((d.get("params") or {}).get("dwell_s", 12.0))
        r = self.mrec(tid)
        if r["visit_since_ns"] is None:
            r["visit_since_ns"] = self.now_ns()
        job = {"target_id": tid, "results": [], "decision_id": d["decision_id"]}
        self.verify_job = job
        self.set_state("VERIFYING", tid)
        threading.Thread(target=self._verify_run, args=(job, dwell), daemon=True).start()
        return {"dwell_s": dwell}

    def _verify_run(self, job, dwell):
        t0, start = time.monotonic(), self.now_ns()
        while time.monotonic() - t0 < dwell:
            self.out("verify", {"target_id": job["target_id"], "decision_id": job["decision_id"]})
            time.sleep(1.0)
            if job["results"] and job["results"][-1].get("status") == "SAME_VICTIM_VERIFIED":
                break
        last = job["results"][-1] if job["results"] else None
        r = self.mrec(job["target_id"])
        st = None if last is None else last.get("status")
        self.event("VERIFICATION_RESULT", target_id=job["target_id"], decision_id=job["decision_id"],
                   status=st, verification=last, visit_verified=r["visit_verified"],
                   visit_contradicted_by=r["visit_contradicted_by"],
                   note=("yeni bagimsiz kara gozlemi yok (duragan tekrar kareler bagimsiz sayilmaz); ziyaret dogrulamasi "
                         "korunur" if st in NO_NEW_EVIDENCE else None),
                   ground_observation=self.ground_summary(start - int(2e9)), n_results=len(job["results"]))
        self.verify_job = None
        if self.state == "VERIFYING":
            self.set_state("IDLE", job["target_id"])

    def _do_report(self, d):
        tid = d["target_id"]
        v = self.victim(tid) or {}
        last = next((x for x in reversed(self.verifs) if (x.get("target_id") or x.get("victim_id")) == tid
                     and x.get("status") == "SAME_VICTIM_VERIFIED"), None)
        self.out("mark", {"target_id": tid, "decision_id": d["decision_id"]})
        self.mrec(tid)["reported"] = True
        rep = {"schema": "rescue_vla_report_v1", "target_id": tid, "decision_id": d["decision_id"],
               "map_xy": (last or {}).get("ground_xy_map") or v.get("map_xy"), "world_xy": v.get("world_xy"),
               "position_sigma_m": v.get("sigma_h_m"), "temperature": v.get("temperature"),
               "detection_confidence": v.get("detection_confidence"), "verification": last,
               "human_liveness": "NOT_VERIFIED", "stamp_ns": self.now_ns(), "session_id": self.session}
        self.out("reports", rep)
        self.event("REPORTED", target_id=tid, report=rep)
        if self.state not in ("NAVIGATING", "VERIFYING"):
            self.set_state("IDLE", None)
        return {"report": rep}

    def _do_stop(self, d):
        if self.task is not None:
            self.out("r18_cancel", {"task_id": self.task["task_id"], "reason": "VLA_STOP"})
        self.out("aerial", {"cmd": "HOLD"})
        self.verify_job = None
        prev = self.active
        self.set_state("STOPPED", prev)
        self.event("STOPPED", decision_id=d["decision_id"], reason="VLA_STOP", cancelled_task=None if self.task is None
                   else self.task["task_id"], requires="OPERATOR_RESUME")
        return {"cancelled_task": None if self.task is None else self.task["task_id"]}

    def _operator(self, d):
        if d and d.get("cmd") == "RESUME" and self.state == "STOPPED":
            if self.task is not None:
                return self.event("RESUME_REFUSED", reason="R18_TASK_STILL_ACTIVE", task_id=self.task["task_id"])
            self.set_state("IDLE", None)
            self.event("RESUMED", reason=d.get("reason"), note="Supervisor/Watchdog kilitleri bu komutla acilmaz")

    # ------------------------------------------------------------------ periyodik
    def _status(self):
        a = self.aerial or {}
        self.out("status", {"schema": "rescue_vla_mission_status_v1", "state": self.state, "active_target": self.active,
                            "active_r18_task": None if self.task is None else self.task["task_id"],
                            "aerial": {"state": a.get("state"), "progress": a.get("progress")},
                            "reported": sorted(k for k, v in self.mission.items() if v["reported"]),
                            "verified": sorted(k for k, v in self.mission.items() if v["verified"]),
                            "session_id": self.session, "stamp_ns": self.now_ns()})

    def _tick(self):
        if self.state == "EXPLORING" and (self.aerial or {}).get("state") == "HOLDING":
            self.set_state("IDLE", None)
        t = self.targets_json()
        if t is not None:
            self.out("victims", t)
        self._status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--session", default="vla")
    a, _ = ap.parse_known_args()
    rclpy.init()
    from rclpy.executors import MultiThreadedExecutor
    n = Manager(a.log_dir, a.session)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == "__main__":
    main()
