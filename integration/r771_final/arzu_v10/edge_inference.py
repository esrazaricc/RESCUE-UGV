#!/usr/bin/env python3
"""Gemstone (kenar) cikarimi ve sure olcumu.

Cikarim: ONNX Runtime CPUExecutionProvider, yalnizca kara modeli (models/v4_kara_320.onnx, degismedi).
Gerekenler: numpy, Pillow, onnxruntime (requirements_gemstone.txt). SciPy ve ROS gerekmez.

Olcum (kartta calistirilir; model cikarimi tamamen calistirilan makinenin CPU'sunda, ONNX Runtime ile yapilir):
  python3 edge_inference.py --run data/sim_W1_B_victims --device-label gemstone --out reports/EDGE_LATENCY_gemstone.json
  * Kayittaki kareler once bellege okunur (disk okuma olcume girmez).
  * Ilk calistirma: runtime/model yukleme suresi (model_load_ms, ORT oturumu + runtime icindeki isinma) ve ilk karenin
    soguk adim suresi (first_frame_step_ms). Ilk --warmup kare istatistiklere katilmaz.
  * Kare basina gecikme (P50 / P95 / ortalama / en cok): model asamalari (pre / infer / nms / fusion / total;
    perception_runtime latency_ms), takip katmani ve tam adim (step cagrisi, duvar saati).
  * FPS: 1000 / ortalama sure (tam adim, model toplami ve yalniz ONNX infer asamasi icin ayri).
  * RAM: surec RSS (yukleme oncesi, model yuklendikten sonra, olcum sonunda) ve tepe RSS (Linux /proc/self/status).
  * Ortam bilgisi (islemci mimarisi, Python, NumPy, ONNX Runtime, is parcacigi sayisi, model SHA-256) dosyaya yazilir.
  * --device-label yalnizca etikettir; olcumun hangi makinede yapildigi "environment" alanindan okunur.
    PC'de alinan olcum Gemstone sonucu olarak raporlanmaz.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import perception_runtime as prt  # noqa: E402
from perception_runtime import PerceptionRuntime, load_npz_triplet  # noqa: E402


class EdgeInference:
    """Kara modeli icin kenar cikarimi (V2 PerceptionRuntime, yalnizca 'ground' oturumu yuklenir)."""

    def __init__(self, config=ROOT / "config.json", profile="validation"):
        t0 = time.perf_counter()
        self.rt = PerceptionRuntime(config, sources=("ground",))
        self.init_ms = (time.perf_counter() - t0) * 1000
        self.profile = profile

    def infer(self, stamp_ns, rgb, thermal, depth, sensor_stamps_ns=None):
        return self.rt.infer("ground", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                             sensor_stamps_ns=sensor_stamps_ns, profile=self.profile)

    def model_info(self):
        return self.rt.model_info()


def environment(rt):
    cfg = rt.cfg
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "cpu part")):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"machine": platform.machine(), "system": platform.platform(), "cpu": cpu or platform.processor() or None,
            "logical_cpus": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
            "onnxruntime": __import__("onnxruntime").__version__, "array_backend": prt.BACKEND,
            "provider": cfg["onnx"]["provider"], "intra_op_threads": cfg["onnx"]["intra_op_threads"],
            "inter_op_threads": cfg["onnx"]["inter_op_threads"]}


def _pct(v):
    a = np.asarray([x for x in v if x is not None], float)
    if not a.size:
        return None
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3)}


def _mem_mb():
    """Surec bellegi (MB): RSS ve tepe RSS (VmHWM). Linux disinda None."""
    out = {"rss": None, "peak_rss": None}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["rss"] = round(int(line.split()[1]) / 1024, 1)
            elif line.startswith("VmHWM:"):
                out["peak_rss"] = round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return out


def _fps(stats):
    return round(1000.0 / stats["mean"], 2) if stats and stats["mean"] else None


def benchmark(run, n=None, warmup=5, tracking_config=ROOT / "tracking_config.json"):
    from victim_tracker import TrackedGroundRuntime
    run = Path(run)
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    if n:
        frames = frames[: n + warmup]
    mem0 = _mem_mb()
    data = [(m, load_npz_triplet(run / m["file"])) for m in frames]
    frame_mb = round(sum(x.nbytes for _, f in data for x in f) / 2**20, 1)
    mem_frames = _mem_mb()
    t0 = time.perf_counter()
    trt = TrackedGroundRuntime(tracking_config)
    init_ms = (time.perf_counter() - t0) * 1000
    mem_loaded = _mem_mb()
    first_ms = None
    lat = {k: [] for k in ("pre", "infer", "nms", "fusion", "total")}
    trk, wall = [], []
    oi = 0
    for i, (m, (rgb, th, d)) in enumerate(data):
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        t = time.perf_counter()
        out = trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        w = (time.perf_counter() - t) * 1000
        if i == 0:
            first_ms = w
        if i < warmup:
            continue
        for k in lat:
            lat[k].append(out["latency_ms"][k])
        trk.append(out["tracking"]["latency_ms"])
        wall.append(w)
    mem_end = _mem_mb()
    mi = trt.rt.model_info()["ground"]
    model_lat = {k: _pct(v) for k, v in lat.items()}
    full = _pct(wall)
    return {"environment": environment(trt.rt), "model_info": mi,
            "recording": run.name, "frames_measured": len(wall), "warmup_frames_excluded": min(warmup, len(data)),
            "first_run": {"runtime_and_model_load_ms": round(init_ms, 2), "onnx_session_load_ms": mi["load_ms"],
                          "onnx_warmup_ms": mi["warmup_ms"],
                          "first_frame_step_ms": None if first_ms is None else round(first_ms, 2)},
            "latency_ms": {"model": model_lat, "tracking": _pct(trk), "full_step_wall": full},
            "fps": {"full_step": _fps(full), "model_total": _fps(model_lat["total"]),
                    "onnx_infer_stage": _fps(model_lat["infer"])},
            "memory_mb": {"rss_before_load": mem0["rss"], "rss_after_reading_frames": mem_frames["rss"],
                          "rss_after_model_load": mem_loaded["rss"], "rss_end": mem_end["rss"],
                          "peak_rss": mem_end["peak_rss"], "preloaded_frames": frame_mb,
                          "model_load_increment": (round(mem_loaded["rss"] - mem_frames["rss"], 1)
                                                   if mem_loaded["rss"] and mem_frames["rss"] else None),
                          "note": "RSS tum Python sureci (numpy, onnxruntime, bellege okunan kareler dahil)."},
            "note": "latency_ms.model.total: perception_runtime tek cagri (girdi dogrulama + pre + infer + nms + "
                    "fusion). full_step_wall: TrackedGroundRuntime.step duvar saati (model + takip)."}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="kayit klasoru (frames.jsonl, odometry.jsonl, frames/)")
    ap.add_argument("--n", type=int, default=None, help="olculecek kare sayisi (varsayilan: hepsi)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--device-label", required=True, help="ornek: gemstone, pc")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = benchmark(a.run, a.n, a.warmup)
    res = {"status": "EDGE_LATENCY_MEASURED", "device_label": a.device_label, **res}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("device_label", "environment", "frames_measured", "first_run", "fps",
                                          "memory_mb")}, indent=1))
    print("latency P50/P95 ms: model", res["latency_ms"]["model"]["total"]["p50"], "/",
          res["latency_ms"]["model"]["total"]["p95"], "| tam adim", res["latency_ms"]["full_step_wall"]["p50"], "/",
          res["latency_ms"]["full_step_wall"]["p95"])


if __name__ == "__main__":
    main()
