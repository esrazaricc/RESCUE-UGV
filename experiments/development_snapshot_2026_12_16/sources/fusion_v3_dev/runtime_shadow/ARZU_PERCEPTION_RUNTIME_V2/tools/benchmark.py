#!/usr/bin/env python3
"""CPU gecikme ve RAM olcumu -> reports/BENCHMARK.json

Her kaynak icin test_yeni goruntulerinden N kare; sensorler onceden bellege okunur (disk okuma olcume girmez).
Model yukleme ve warm-up suresi ayri, kare basina pre/infer/nms/fusion/total ayri raporlanir.
Bu olcum calistirilan bilgisayarin CPU'sudur; Gemstone kart performansi DEGILDIR.

Calistirma: python tools/benchmark.py --arzu-v4 ~/rescue_ugv/arzu_v4 --n 100
"""
import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import psutil

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
from perception_runtime import (PerceptionRuntime, load_depth_png_mm_as_m, load_rgb_png,  # noqa: E402
                                load_thermal_png_centikelvin)


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def pct(v):
    a = np.asarray([x for x in v if x is not None], float)
    if not a.size:
        return None
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arzu-v4", type=Path, default=Path.home() / "rescue_ugv/arzu_v4")
    ap.add_argument("--config", type=Path, default=PKG / "config.json")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup-frames", type=int, default=5)
    ap.add_argument("--out", type=Path, default=PKG / "reports/BENCHMARK.json")
    a = ap.parse_args()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    rt = PerceptionRuntime(a.config)
    init_ms = (time.perf_counter() - t0) * 1000
    rss_loaded = proc.memory_info().rss
    cfg = rt.cfg
    out = {"status": None, "platform": {
        "label": "Yerel PC CPU (WSL2). Gemstone O1 kartinda OLCULMEDI; kart performansi olarak raporlanamaz.",
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.platform(), "python": platform.python_version(),
        "onnxruntime": __import__("onnxruntime").__version__, "numpy": np.__version__,
        "array_backend": __import__("perception_runtime").BACKEND,
        "provider": cfg["onnx"]["provider"], "intra_op_threads": cfg["onnx"]["intra_op_threads"],
        "inter_op_threads": cfg["onnx"]["inter_op_threads"], "npu_used": False},
        "model_info": rt.model_info(), "runtime_init_ms_total": round(init_ms, 2),
        "memory_mb": {"rss_before_init": round(rss0 / 2**20, 1), "rss_after_model_load": round(rss_loaded / 2**20, 1)},
        "sources": {}}
    rss_max = rss_loaded
    frame_bytes = 0
    for src, ds in (("ground", "dataset_kara_v4"), ("aerial", "dataset_hava_v4")):
        root = a.arzu_v4 / ds / "test_yeni"
        names = sorted(p.name for p in (root / "images").glob("*.png"))[: a.n]
        frames = []
        for n in names:
            frames.append((load_rgb_png(root / "images" / n), load_thermal_png_centikelvin(root / "thermal" / n),
                           load_depth_png_mm_as_m(root / "depth" / n)))
        frame_bytes += sum(x.nbytes for f in frames for x in f)
        s = 1_000_000_000
        st = {"rgb": s, "thermal": s, "depth": s}
        for prof in (("validation", "compatibility") if src == "ground" else ("validation",)):
            for f in frames[: a.warmup_frames]:
                rt.infer(src, s, *f, st, profile=prof)
            lat = {k: [] for k in ("pre", "infer", "nms", "fusion", "total")}
            wall, cands, hyps = [], 0, 0
            for f in frames:
                t = time.perf_counter()
                r = rt.infer(src, s, *f, st, profile=prof)
                wall.append((time.perf_counter() - t) * 1000)
                for k in lat:
                    lat[k].append(r["latency_ms"][k])
                cands += r["candidate_count"]
                hyps += r["thermal_hypothesis_count"] or 0
                rss_max = max(rss_max, proc.memory_info().rss)
            key = f"{src}/{prof}"
            out["sources"][key] = {"model": cfg[src]["model"]["name"], "profile": prof, "frames_measured": len(frames),
                                   "warmup_frames_excluded": a.warmup_frames, "input_hw": cfg[src]["image_hw"],
                                   "latency_ms": {k: pct(v) for k, v in lat.items()}, "wall_ms_per_infer_call": pct(wall),
                                   "candidates_total": cands, "thermal_depth_hypotheses_total": hyps,
                                   "note": ("pre/infer/nms/fusion ayri asamalardir; fusion kara termal hipotez kanalini "
                                            "da icerir; total girdi dogrulama dahil tek cagri suresi.")}
            print(key, json.dumps(out["sources"][key]["latency_ms"]), flush=True)
    out["memory_mb"]["rss_max_during_inference_sampled"] = round(rss_max / 2**20, 1)
    out["memory_mb"]["ru_maxrss_process_peak"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    out["memory_mb"]["preloaded_test_frames"] = round(frame_bytes / 2**20, 1)
    out["memory_mb"]["rss_max_minus_preloaded_frames"] = round((rss_max - frame_bytes) / 2**20, 1)
    out["memory_mb"]["note"] = "RSS tum Python sureci (numpy, varsa scipy, Pillow, iki ORT oturumu ve bellege okunan test kareleri dahil)."
    out["status"] = "BENCHMARK_COMPLETE"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(out["status"], json.dumps(out["memory_mb"]), flush=True)


if __name__ == "__main__":
    main()
