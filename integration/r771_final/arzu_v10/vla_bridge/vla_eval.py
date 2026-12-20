#!/usr/bin/env python3
"""V10 canli test degerlendirmesi (YALNIZ TEST; sistem bu dosyayi kullanmaz).
TEST_OYNATICI.json + vla_io.jsonl -> karar/olay ozeti, raporlanan kazazedelerin gercek govde merkezine hatasi.
Gercek govde merkezleri: Sahra enkaz dunyasi victim_01..03 mesh sinir kutusu merkezi (V9.1 degerlendirmesiyle ayni
sabitler). Yalniz puanlama icindir; calisan sistem kazazede konumunu SDF'ten ya da Gazebo'dan almaz.
  python3 vla_eval.py LOG_DIR  -> LOG_DIR/VLA_TEST_SONUC.json
"""
import json
import math
import sys
from pathlib import Path

GT = {"victim_01": (-13.55, -3.74), "victim_02": (-11.151, -6.203), "victim_03": (13.753, -7.608)}


def main():
    log = Path(sys.argv[1])
    t = json.loads((log / "TEST_OYNATICI.json").read_text())
    rows = []
    for r in t["reports"]:
        xy = r.get("map_xy")
        near = min(GT, key=lambda k: math.dist(GT[k], xy)) if xy else None
        ver = r.get("verification") or {}
        sv = ver.get("same_victim") or {}
        rows.append({"target_id": r["target_id"], "gt_nearest": near,
                     "report_err_to_body_center_m": None if near is None else round(math.dist(GT[near], xy), 3),
                     "verification_status": ver.get("status"),
                     "aerial_ground_dist_m": sv.get("dist_m"),
                     "sahra_030_rule": None if sv.get("dist_m") is None else sv["dist_m"] <= 0.30})
    ev = t["events"]
    kinds = {}
    for e in ev:
        kinds[e["event"]] = kinds.get(e["event"], 0) + 1
    r18 = [e for e in ev if e["event"] == "R18_STATUS"]
    res = {"decisions": [{"id": x["decision"]["decision_id"], "decision": x["decision"]["decision"],
                          "target": x["decision"]["target_id"], "accepted": (x["ack"] or {}).get("accepted"),
                          "reason": (x["ack"] or {}).get("reason"), "as_expected": x["as_expected"]}
                         for x in t["decisions"]],
           "event_counts": kinds,
           "r18_statuses": [(e["target_id"], e["task_id"], e["status"], e.get("reason"),
                             (e.get("metrics") or {}).get("dist_to_target_m")) for e in r18],
           "arrivals": [{"target_id": e["target_id"], "ground_observation": e.get("ground_observation"),
                         "arrival_verification": (e.get("arrival_verification") or {}).get("status")}
                        for e in ev if e["event"] == "ARRIVED"],
           "verifications": [{"target_id": e["target_id"], "status": e.get("status")}
                             for e in ev if e["event"] == "VERIFICATION_RESULT"],
           "reports": rows,
           "distinct_gt_reported": len({r["gt_nearest"] for r in rows if r["gt_nearest"]}),
           "wrong_or_duplicate_reports": len(rows) - len({r["gt_nearest"] for r in rows if r["gt_nearest"]}),
           "summary": t["summary"]}
    (log / "VLA_TEST_SONUC.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("event_counts", "reports", "distinct_gt_reported", "summary")}, indent=1,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
