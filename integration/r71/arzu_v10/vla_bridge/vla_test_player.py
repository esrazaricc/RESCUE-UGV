#!/usr/bin/env python3
"""V10 TEST KOMUT OYNATICISI. GERCEK VLA DEGILDIR. Tum kararlarda source = "TEST_COMMAND_NOT_VLA".

Gemstone'daki VLA modeli baglanana kadar arayuzu uctan uca denemek icin basit, sabit bir test politikasi:
  0. Olumsuz testler: bilinmeyen hedefe REPORT (beklenen: UNKNOWN_TARGET_ID).
  1. EXPLORE (hava araci serit taramasi) -> EXPLORE_DONE.
  2. Uygun hedefler (/rescue/vla/victims eligible_target_ids) kimlik sirasiyla:
       ilk hedefte dogrulamadan REPORT (beklenen: TARGET_NOT_VERIFIED);
       APPROACH -> ARRIVED | NAVIGATION_FAILED; VERIFY -> VERIFICATION_RESULT;
       ziyaret dogrulandiysa (visit_verified) REPORT, dogrulanmadiysa APPROACH tekrar (alternatif gozlem noktasi, en fazla --max-approach).
     Ikinci hedefte STOP testi: APPROACH'tan --stop-after-s sonra STOP -> STOPPED; STOP sonrasi APPROACH
     (beklenen: STOPPED_OPERATOR_RESUME_REQUIRED); operator RESUME; ayni hedefe yeniden APPROACH.
  3. Tum hedefler bitince yeniden EXPLORE (dogrulamadan sonra aramaya devam) ve yeni uygun hedef varsa 2'ye don.
  4. Son STOP. Tum giris/cikislar --out klasorune yazilir (TEST_OYNATICI.json).
Kazazede konumu kullanmaz (yalniz /rescue/vla/victims kimlikleri).
"""
import argparse
import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

SRC = "TEST_COMMAND_NOT_VLA"


class Player(Node):
    def __init__(self):
        super().__init__("vla_test_player", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(String, "/rescue/vla/decision", 10)
        self.pub_op = self.create_publisher(String, "/rescue/vla/operator", 10)
        self.victims, self.status, self.acks, self.events, self.reports = None, None, [], [], []
        self.n = 0
        for t, f in (("/rescue/vla/victims", "victims"), ("/rescue/vla/mission_status", "status")):
            self.create_subscription(String, t, lambda m, f=f: setattr(self, f, json.loads(m.data)), 10)
        self.create_subscription(String, "/rescue/vla/decision_ack", lambda m: self.acks.append(json.loads(m.data)), 10)
        self.create_subscription(String, "/rescue/vla/events", lambda m: self.events.append(json.loads(m.data)), 10)
        self.create_subscription(String, "/rescue/vla/reports", lambda m: self.reports.append(json.loads(m.data)), 10)
        self.log = []

    def spin_for(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def decide(self, kind, target=None, params=None, expect_accept=True):
        self.n += 1
        d = {"schema": "rescue_vla_decision_v1", "decision_id": f"test-{self.n:03d}", "decision": kind,
             "target_id": target, "params": params or {}, "source": SRC,
             "note": "TEST KOMUTU - gercek VLA karari degildir"}
        self.pub.publish(String(data=json.dumps(d)))
        ack = self.wait(lambda: next((a for a in self.acks if a.get("decision_id") == d["decision_id"]), None), 10)
        ok = ack is not None and bool(ack.get("accepted")) == expect_accept
        self.log.append({"t_wall": round(time.time(), 2), "decision": d, "ack": ack, "expected_accept": expect_accept,
                         "as_expected": ok})
        print(f"KARAR {d['decision_id']} {kind} {target or ''} -> {None if ack is None else ack.get('accepted')} "
              f"{'' if ack is None else ack.get('reason') or ''} {'BEKLENEN' if ok else 'BEKLENMEYEN'}", flush=True)
        return ack

    def wait(self, cond, timeout):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            r = cond()
            if r:
                return r
            rclpy.spin_once(self, timeout_sec=0.1)
        return None

    def wait_event(self, kinds, target=None, since=0, timeout=600):
        def c():
            for e in self.events[since:]:
                if e.get("event") in kinds and (target is None or e.get("target_id") == target):
                    return e
        e = self.wait(c, timeout)
        print(f"OLAY {None if e is None else e['event']} {target or ''} "
              f"{'' if e is None else (e.get('status') or e.get('reason') or '')}", flush=True)
        return e

    def eligible(self):
        v = self.victims or {}
        return [t["target_id"] for t in v.get("targets", []) if t.get("eligible_for_visit")
                and t.get("r18_task") is not None and not (t.get("mission") or {}).get("reported")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-approach", type=int, default=2)
    ap.add_argument("--stop-after-s", type=float, default=6.0)
    ap.add_argument("--wait-candidates-s", type=float, default=240.0)
    ap.add_argument("--explore-rounds", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    p = Player()
    p.wait(lambda: p.status is not None and p.victims is not None, 300)
    print("SISTEM GORULDU", flush=True)
    p.decide("REPORT", "V999", expect_accept=False)                       # olumsuz: bilinmeyen hedef
    done, stop_tested, report_neg_tested, per_target = set(), False, False, {}
    for rnd in range(a.explore_rounds):
        k = len(p.events)
        p.decide("EXPLORE")
        p.wait_event(("EXPLORE_DONE",), since=k, timeout=600)
        p.wait(lambda: [t for t in p.eligible() if t not in done] or None, a.wait_candidates_s if rnd == 0 else 30)
        while True:
            todo = [t for t in p.eligible() if t not in done]
            if not todo:
                break
            tid = sorted(todo)[0]
            rec = per_target.setdefault(tid, {"approaches": [], "verifications": [], "reported": False})
            if not report_neg_tested:
                p.decide("REPORT", tid, expect_accept=False)               # olumsuz: dogrulanmadan rapor
                report_neg_tested = True
            if not stop_tested and len(done) >= 1:                         # STOP testi (ikinci hedef)
                k = len(p.events)
                p.decide("APPROACH", tid)
                p.spin_for(a.stop_after_s)
                p.decide("STOP")
                p.wait_event(("STOPPED",), since=k, timeout=30)
                p.wait_event(("NAVIGATION_FAILED",), target=tid, since=k, timeout=60)
                p.decide("APPROACH", tid, expect_accept=False)             # STOP sonrasi operator onayi gerekir
                p.pub_op.publish(String(data=json.dumps({"cmd": "RESUME", "reason": "TEST: operator onayi"})))
                p.wait_event(("RESUMED",), since=k, timeout=20)
                stop_tested = True
                rec["stop_test"] = True
            for att in range(a.max_approach):
                k = len(p.events)
                ack = p.decide("APPROACH", tid)
                if not (ack and ack.get("accepted")):
                    break
                e = p.wait_event(("ARRIVED", "NAVIGATION_FAILED"), target=tid, since=k, timeout=600)
                rec["approaches"].append(e)
                if e is None or e["event"] != "ARRIVED":
                    continue
                if e.get("merged_into"):                                   # algilama adayi baska kimlikle birlestirdi
                    rec["merged_into"] = e["merged_into"]
                    break
                k = len(p.events)
                p.decide("VERIFY", tid, {"dwell_s": 12})
                v = p.wait_event(("VERIFICATION_RESULT",), target=tid, since=k, timeout=60)
                rec["verifications"].append(v)
                if v and v.get("visit_verified"):
                    k = len(p.events)
                    p.decide("REPORT", tid)
                    rec["reported"] = bool(p.wait_event(("REPORTED",), target=tid, since=k, timeout=20))
                    break
            done.add(tid)
    p.decide("STOP")
    p.spin_for(3)
    res = {"note": "TEST KOMUT OYNATICISI - gercek VLA degil", "decisions": p.log, "events": p.events,
           "reports": p.reports, "per_target": per_target,
           "summary": {"decisions": len(p.log), "unexpected": sum(not x["as_expected"] for x in p.log),
                       "reported": sorted(r["target_id"] for r in p.reports),
                       "targets_processed": sorted(done), "stop_tested": stop_tested},
           "final_victims": p.victims, "final_status": p.status}
    (out / "TEST_OYNATICI.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("TEST_OZET", json.dumps(res["summary"]), flush=True)
    p.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
