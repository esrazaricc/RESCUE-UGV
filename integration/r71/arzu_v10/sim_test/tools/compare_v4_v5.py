#!/usr/bin/env python3
"""V4 ve V5 simulasyon sonuclarini ayni metriklerle karsilastirir (reports/*.json -> reports/V5_VS_V4_SIM.json).

Kazazede bazinda: kacirilan (gorunur ama hic hedefe baglanmayan), ID degisimi; hedef bazinda: dogrulanmis /
dogrulanmamis yanlis pozitif ve kaynagi (en yakin sahne nesnesi). Gercek konum yalnizca olcumde.
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports"
V4R = Path(__file__).resolve().parents[3] / "perception_runtime_v4" / "reports"
PAIRS = {"hot_objects_W1W2": ("V4_SIM_HOT_OBJECTS_W1W2.json", "V5_SIM_HOT_OBJECTS_W1W2.json"),
         "D2_independent": ("V4_SIM_D2_INDEPENDENT.json", "V5_SIM_D2_INDEPENDENT.json"),
         "V3_worlds": ("V4_SIM_V3_WORLDS.json", "V5_SIM_V3_WORLDS.json"),
         "S71_new_scene": ("V4_BASELINE_SIM_S71.json", "V5_SIM_S71.json")}   # V4 kodu yeni kayitlarda (V5 reports)


def load(p):
    r = json.load(open(p))
    return r["runs"] if isinstance(r, dict) and "runs" in r else r


def per_run(run):
    v = run["v3"]
    src = {}
    for f in v["fp_target_list"]:
        k = (f.get("source") or "?").replace("like:", "")
        d = src.setdefault(k, {"unconfirmed": 0, "confirmed": 0})
        d["confirmed" if f["confirmed"] else "unconfirmed"] += 1
    vic = {k: x for k, x in run["victims"].items() if (x.get("visible_frames") or 0) > 0}   # gorunen kazazedeler
    missed = [k for k, x in vic.items() if not x.get("v3_detected")]
    sw = {k: x.get("id_switches") for k, x in vic.items()}
    ntid = {k: len(x.get("v3_target_ids") or []) for k, x in vic.items()}
    conf = {k: bool(x.get("v3_confirmed")) for k, x in vic.items()}
    mp = v.get("map_position_error_m")
    return {"run": run["run"], "fp_targets": v["fp_targets"], "fp_confirmed": v["fp_confirmed_targets"],
            "fp_by_source": src, "victims": len(vic), "missed": missed, "id_switches": sw, "ids_per_victim": ntid,
            "victim_confirmed": conf, "map_error": mp}


def total(rows):
    return {"fp_targets": sum(r["fp_targets"] for r in rows), "fp_confirmed": sum(r["fp_confirmed"] for r in rows),
            "victims": sum(r["victims"] for r in rows), "missed": sum(len(r["missed"]) for r in rows),
            "victims_confirmed": sum(sum(r["victim_confirmed"].values()) for r in rows),
            "id_switches": sum(sum(x or 0 for x in r["id_switches"].values()) for r in rows)}


def main():
    out = {}
    for name, (a, b) in PAIRS.items():
        pa, pb = (V4R / a) if (V4R / a).exists() else (R / a), R / b
        if not pb.exists():
            continue
        ra = [per_run(x) for x in load(pa)]
        rb = [per_run(x) for x in load(pb)]
        src = {}
        for tag, rows in (("V4", ra), ("V5", rb)):
            for r in rows:
                for k, d in r["fp_by_source"].items():
                    s = src.setdefault(k, {"V4": {"unconfirmed": 0, "confirmed": 0}, "V5": {"unconfirmed": 0, "confirmed": 0}})
                    s[tag]["unconfirmed"] += d["unconfirmed"]
                    s[tag]["confirmed"] += d["confirmed"]
        out[name] = {"V4": total(ra), "V5": total(rb), "fp_by_source": src, "runs_V4": ra, "runs_V5": rb}
        print(name, json.dumps({"V4": out[name]["V4"], "V5": out[name]["V5"]}))
        for k, s in sorted(src.items()):
            print("   ", k, s)
    (R / "V5_VS_V4_SIM.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
