#!/usr/bin/env python3
"""V8 yeniden oynatma: kayitli V7 sim karelerini (raw_v7) LivePerception'a CANLI AKIS gibi verir (kare kare, zaman
damgasi sirasiyla; hava kareleri once). Gercek kazazede konumu girdi degildir; yalniz degerlendirmede (GT) kullanilir.

  python3 replay_v8.py --raw sim_test/raw_v7 --run W1_on_W1V7_lie [--out cikti.jsonl]
World->Map: kara robotunun SLAM haritasi baslangic pozunda baslar (map->odom = birim). Esra'nin kayit modulu yerine,
`world_from_map` robotun baslangic pozundan (kazazede konumu degil) uretilir ve WorldMapTransform'a calisma zamaninda verilir.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_perception import LivePerception  # noqa: E402
from map_frame import WorldMapTransform  # noqa: E402


def quat_yaw(y):
    return (0.0, 0.0, math.sin(y / 2), math.cos(y / 2))


def load_run(raw, run):
    d = Path(raw) / run
    frames = [json.loads(l) for l in open(d / "frames.jsonl")]
    odo = [json.loads(l) for l in open(d / "odometry.jsonl")]
    gt = json.loads((d / "ground_truth.json").read_text())
    sc = json.loads((d / "scenario.json").read_text())
    return d, frames, odo, gt, sc


def make_world_map(gt):
    """Esra'nin registration.json bicimi: kara haritasinin dunyadaki konumu = odom baslangic pozu."""
    ox, oy, oyaw = gt["odom_origin_world_xy_yaw"]
    wm = WorldMapTransform()
    wm.set_from_registration({"world_from_map": {"xy_m": [ox, oy], "yaw_deg": math.degrees(oyaw)},
                              "registration_validated": True, "source": "sim_start_pose", "p90_nn_error_m": 0.05})
    return wm


def aerial_frames(raw, world, view, t_shift_ns):
    d = Path(raw) / f"AERIAL_{world}_{view}"
    out = []
    if d.exists():
        for l in open(d / "frames.jsonl"):
            f = json.loads(l)
            arr = np.load(d / f["file"])
            out.append((f, arr))
    return out


def run_replay(raw, run, lp=None, max_frames=None, aerial=True, sink=None, noise=False):
    d, frames, odo, gt, sc = load_run(raw, run)
    wm = make_world_map(gt)
    origin = gt["odom_origin_world_xy_yaw"]
    lp = lp or LivePerception(world_map=wm)
    lp.world_map.__dict__.update(wm.__dict__)
    lp.set_map_validation(True, "replay: map = odom baslangic pozu")
    envs = []
    t0 = frames[0]["stamp_ns"]
    if aerial:
        af = aerial_frames(raw, gt["world"], gt["view"], 0)
        if af:
            shift = (t0 - 3_000_000_000) - af[0][0]["stamp_ns"]
            for f, arr in af:
                st = f["stamp_ns"] + shift
                tf = f["tf_map_from_optical"]
                lp.add_aerial_transform(st - 10**8, tf["frame_id"], tf["child_frame_id"], tf["xyz"], tf["quat_xyzw"])
                lp.add_aerial_transform(st + 10**8, tf["frame_id"], tf["child_frame_id"], tf["xyz"], tf["quat_xyzw"])
                e = lp.process_aerial(st, arr["rgb"], arr["thermal"], arr["depth"],
                                      {k: v + shift for k, v in f["sensor_stamps_ns"].items()}, now_ns=st)
                envs.append(e)
                if sink:
                    sink(e)
    oi = 0
    for n, f in enumerate(frames):
        if max_frames and n >= max_frames:
            break
        st = f["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= st + 60_000_000:
            r = odo[oi]
            lp.add_odometry(r["stamp_ns"], r["frame_id"], r["child_frame_id"], r["xyz"], r["quat_xyzw"])
            lp.add_transform(r["stamp_ns"], "map", "rescue_ugv/odom", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            oi += 1
        arr = np.load(d / f["file"])
        e = lp.process_ground(st, arr["rgb"], arr["thermal"], arr["depth"], f["sensor_stamps_ns"], now_ns=st)
        envs.append(e)
        if sink:
            sink(e)
    return lp, envs, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(Path(__file__).resolve().parent / "sim_test/raw_v7"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    f = open(a.out, "w") if a.out else None
    import vla_interface as vi
    lp, envs, gt = run_replay(a.raw, a.run, sink=(lambda e: f.write(vi.to_json(e) + "\n")) if f else None)
    last = envs[-1]
    print("frames", len(envs), "targets", last["target_count"])
    for t in last["targets"]:
        print(t["target_id"], t["tracking_status"], t["map_xy"], t["current_confirmation"]["confirmed"],
              t["historical_confirmation"]["confirmed"], t["independent_observation_count"], t["recommended_observation"])
    print(json.dumps(lp.perf()))


if __name__ == "__main__":
    main()
