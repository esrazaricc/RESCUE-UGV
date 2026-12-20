#!/usr/bin/env python3
"""V5 ve V6 sonuclarini ayni metriklerle karsilastirir -> reports/V6_VS_V5.json.
Kumeler: bagimsiz test (V6 S71 kayitlari; V5 kodu ayni kayitlarda) ve gelistirme/kalibrasyon (V4/V5 kayitlari)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports"
V5R = Path(__file__).resolve().parents[3] / "perception_runtime_v5" / "reports"
PAIRS = {
    "test_H_O_F": (R / "V5_ON_V6_TEST_TRACKING.json", R / "V6_TEST_TRACKING.json"),
    "dev_hot_W1W2": (V5R / "V5_SIM_HOT_OBJECTS_W1W2.json", R / "V6_DEV_HOT_W1W2.json"),
    "dev_D2": (V5R / "V5_SIM_D2_INDEPENDENT.json", R / "V6_DEV_D2.json"),
    "dev_S71_V5runs": (V5R / "V5_SIM_S71.json", R / "V6_DEV_S71_V5RUNS.json"),
    "dev_V3_worlds": (V5R / "V5_SIM_V3_WORLDS.json", R / "V6_DEV_V3_WORLDS.json"),
}


def per_run(run):
    v = run["v3"]
    src = {}
    for f in v["fp_target_list"]:
        k = (f.get("source") or "?").replace("like:", "")
        d = src.setdefault(k, {"unconfirmed": 0, "confirmed": 0})
        d["confirmed" if f["confirmed"] else "unconfirmed"] += 1
    vic = {k: x for k, x in run["victims"].items() if (x.get("visible_frames") or 0) > 0}
    return {"run": run["run"], "fp_targets": v["fp_targets"], "fp_confirmed": v["fp_confirmed_targets"],
            "fp_by_source": src, "victims": len(vic), "missed": [k for k, x in vic.items() if not x.get("v3_detected")],
            "not_confirmed": [k for k, x in vic.items() if not x.get("v3_confirmed")],
            "id_switches": {k: x.get("id_switches") for k, x in vic.items()},
            "reid_same_id": {k: [x.get("reid_same_id"), x.get("reid_events")] for k, x in vic.items()},
            "map_error": v.get("map_position_error_m")}


def total(rows):
    return {"fp_targets": sum(r["fp_targets"] for r in rows), "fp_confirmed": sum(r["fp_confirmed"] for r in rows),
            "victims": sum(r["victims"] for r in rows), "missed": sum(len(r["missed"]) for r in rows),
            "not_confirmed": sum(len(r["not_confirmed"]) for r in rows),
            "id_switches": sum(sum(x or 0 for x in r["id_switches"].values()) for r in rows)}


def main():
    out = {}
    for name, (a, b) in PAIRS.items():
        if not (a.exists() and b.exists()):
            print("skip", name)
            continue
        ra = [per_run(x) for x in json.load(open(a))]
        rb = [per_run(x) for x in json.load(open(b))]
        src = {}
        for tag, rows in (("V5", ra), ("V6", rb)):
            for r in rows:
                for k, d in r["fp_by_source"].items():
                    s = src.setdefault(k, {"V5": [0, 0], "V6": [0, 0]})
                    s[tag][0] += d["unconfirmed"]
                    s[tag][1] += d["confirmed"]
        out[name] = {"V5": total(ra), "V6": total(rb), "fp_by_source_[unconfirmed,confirmed]": src,
                     "runs_V5": ra, "runs_V6": rb}
        print(name, json.dumps({"V5": out[name]["V5"], "V6": out[name]["V6"]}))
        for k, s in sorted(src.items()):
            print("    ", k, s)
    (R / "V6_VS_V5.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
