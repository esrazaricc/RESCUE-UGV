#!/usr/bin/env python3
"""V6 donmus sensor testi (kayit uzerinde enjeksiyon).

Kaydin her durusu bittikten sonra robot hareket ederken, sensor icerigi durusun son karesinde 'donmus' gibi
(ayni ham icerik, yeni zaman damgasi) verilir; odometri gercek hareketi yansitir. Beklenen: FROZEN_SENSOR, varis
dogrulamasi YOK. Ayrica ayni senaryoda sensor zaman damgasi da ilerlemezse (bayat damga) kare islenmez.
Karsilastirma icin ayni kayit enjeksiyonsuz da calistirilir. Gercek poz yalnizca durus/hareket ayrimi icindir.

  python eval_frozen_v6.py --runs ../raw/S71_C_victims --out ../../reports/V6_TEST_FROZEN_SENSOR.json
"""
import argparse
import json
from pathlib import Path

from eval_approach import stops
from evaluate import RT_DIR  # noqa: F401
from perception_runtime import load_npz_triplet
from target_tracker import TrackedGroundRuntime


def run_one(run, freeze, stale_stamps=False, n_freeze=15):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    gtf = {f["stamp_ns"]: f for f in gt["frames"]}
    st = stops(frames, gtf)
    stop_end = {s[-1] for s in st}
    trt = TrackedGroundRuntime(RT_DIR / "tracking_config.json")
    oi, frozen_src, left = 0, None, 0
    res = {"frames_frozen_injected": 0, "frozen_flags": 0, "arrival_claims_while_frozen": 0,
           "arrival_claims_total": 0, "stale_stamp_frames_skipped": 0}
    last_stamps = None
    for i, m in enumerate(frames):
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        if freeze and left > 0:
            fm = frozen_src
            res["frames_frozen_injected"] += 1
            left -= 1
            ss = dict(last_stamps) if stale_stamps else m["sensor_stamps_ns"]
        else:
            fm = m
            ss = m["sensor_stamps_ns"]
            last_stamps = ss
        rgb, th, d = load_npz_triplet(run / fm["file"])
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=ss)
        injected = freeze and fm is not m
        if out["tracking"].get("duplicate_reason") == "same_sensor_stamps":
            res["stale_stamp_frames_skipped"] += 1
        if out["tracking"].get("content_repeat") == "FROZEN_SENSOR":
            res["frozen_flags"] += 1
        claims = sum(1 for t in out["targets"] if (t.get("approach") or {}).get("status") == "ARRIVAL_VERIFIED")
        res["arrival_claims_total"] += claims
        if injected:
            res["arrival_claims_while_frozen"] += claims
        if i in stop_end:
            frozen_src, left = m, n_freeze
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"note": __doc__.strip().splitlines()[0], "runs": {}}
    for r in map(Path, a.runs):
        out["runs"][r.name] = {"no_injection": run_one(r, False), "frozen_content_new_stamps": run_one(r, True),
                               "frozen_content_stale_stamps": run_one(r, True, stale_stamps=True)}
        print(r.name, json.dumps(out["runs"][r.name]), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
