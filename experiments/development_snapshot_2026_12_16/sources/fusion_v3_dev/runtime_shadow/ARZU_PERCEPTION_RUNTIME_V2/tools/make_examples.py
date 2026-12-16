#!/usr/bin/env python3
"""examples/ klasorundeki ornek JSON ciktilarini gercek karelerden uretir.

Calistirma: python tools/make_examples.py [~/rescue_ugv/arzu_v4] [~/rescue_ugv/v2_data]
"""
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
from perception_runtime import (PerceptionRuntime, load_depth_png_mm_as_m, load_npz_triplet, load_rgb_png,  # noqa: E402
                                load_thermal_png_centikelvin, to_json)

V4 = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "rescue_ugv/arzu_v4"
REPLAY = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "rescue_ugv/v2_data"
rt = PerceptionRuntime(PKG / "config.json")
S = 1_000_000_000


def load(ds, name):
    r = V4 / ds / "test_yeni"
    return (load_rgb_png(r / "images" / name), load_thermal_png_centikelvin(r / "thermal" / name),
            load_depth_png_mm_as_m(r / "depth" / name))


def first_positive(ds):
    r = V4 / ds / "test_yeni"
    for p in sorted((r / "images").glob("*.png")):
        lab = r / "labels" / f"{p.stem}.txt"
        if lab.exists() and lab.read_text().strip():
            return p.name


g = first_positive("dataset_kara_v4")
a = sorted(p.name for p in (V4 / "dataset_hava_v4/test_yeni/images").glob("*.png"))[5]
rgb, th, d = load("dataset_kara_v4", g)
st = {"rgb": S, "thermal": S, "depth": S}
ex = {
    "ground_full.json": (rt.infer("ground", S, rgb, th, d, st), g),
    "ground_full_compatibility.json": (rt.infer("ground", S, rgb, th, d, st, profile="compatibility"), g),
    "ground_depth_missing.json": (rt.infer("ground", S, rgb, th, None, {"rgb": S, "thermal": S}), g),
    "ground_thermal_stamp_mismatch.json": (rt.infer("ground", S, rgb, th, d, {**st, "thermal": S + 50_000_000}), g),
}
rgb, th, d = load("dataset_hava_v4", a)
ex["aerial_full.json"] = (rt.infer("aerial", S, rgb, th, d, st), a)
cap = REPLAY / "stationary_ground/STATIONARY_CAPTURE.json"
if cap.exists():
    r0 = json.loads(cap.read_text(encoding="utf-8"))["samples"][0]
    rgb, th, d = load_npz_triplet(cap.parent / r0["file"])
    s0 = r0["stamps_ns"]
    for prof in ("validation", "compatibility"):
        ex[f"ground_replay_stationary_{prof}.json"] = (
            rt.infer("ground", s0["rgb"], rgb, th, d, s0, profile=prof), f"ARZU_V2_TAM_REPLAY stationary_ground/{r0['file']}")
(PKG / "examples").mkdir(exist_ok=True)
for name, (out, src) in ex.items():
    out["example_input"] = {"source_frame": src,
                            "note": "Ornek cikti; latency degerleri tek bir yerel PC CPU calismasindan (Gemstone degil)."}
    (PKG / "examples" / name).write_text(to_json(out, indent=2) + "\n", encoding="utf-8")
    print(name, out["profile"], out["sensor_status"], out["candidate_count"], out["thermal_hypothesis_count"])
