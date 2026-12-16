#!/usr/bin/env python3
"""Gemstone (ARM64, Python 3.10, ONNX Runtime 1.20.1) uyumluluk denetimi. Yalnizca numpy, Pillow, onnxruntime gerekir;
pytest/scipy/cv2/psutil GEREKMEZ.

  1) Ortam: Python/ORT/numpy/Pillow surumleri, mimari, SciPy var mi, kullanilan dizi arka ucu.
  2) Algoritmik davranis: paketteki ornek kareler (tests/data) ve sentetik sahneler iki profilde calistirilir;
     sonuc reports/GEMSTONE_REFERENCE.json (PC'de uretilen referans) ile karsilastirilir.
     Statuler, kimlikler, termal/derinlik kanitlari ve hipotezler birebir; kutu/guven icin ORT surum farkina karsi
     tolerans (0.1 px, 0.001) uygulanir ve en buyuk fark raporlanir.
  3) NumPy yedegi: SciPy kuruluysa BACKEND="numpy" ciktisinin SciPy ile ayni oldugu ayrica denetlenir.
  4) Istege bagli (--latency N): kart uzerinde gecikme olcumu (bu karttaki olcum olarak etiketlenir).

Kartta:   python3 tools/gemstone_check.py --out reports/GEMSTONE_CHECK_<cihaz>.json [--latency 50]
PC'de referans uretimi: python tools/gemstone_check.py --make-reference
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import perception_runtime as pr  # noqa: E402
from perception_runtime import PerceptionRuntime, to_json  # noqa: E402

REF = PKG / "reports/GEMSTONE_REFERENCE.json"
S = 9_000_000_000
BOX_TOL, CONF_TOL = 0.1, 0.001


def frame(kind):
    root = PKG / "tests/data" / kind
    p = next((root / "images").glob("*.png"))
    return (pr.load_rgb_png(p), pr.load_thermal_png_centikelvin(root / "thermal" / p.name),
            pr.load_depth_png_mm_as_m(root / "depth" / p.name))


def synthetic():
    t = np.full((240, 320), 29315, np.uint16)
    t[100:120, 100:120] = 30500
    t[30:33, 200:203] = 30500
    d = np.full((240, 320), 5.0, np.float32)
    d[100:120, 110:120] = np.nan
    return t, d


def cases(rt):
    st = {"rgb": S, "thermal": S, "depth": S}
    out = {}
    g = frame("ground")
    a = frame("aerial")
    for p in pr.PROFILES:
        out[f"ground_full_{p}"] = rt.infer("ground", S, *g, st, profile=p)
        out[f"ground_depth_missing_{p}"] = rt.infer("ground", S, g[0], g[1], None, {"rgb": S, "thermal": S}, profile=p)
        out[f"ground_thermal_mismatch_{p}"] = rt.infer("ground", S, *g, {**st, "thermal": S + 1}, profile=p)
        out[f"aerial_full_{p}"] = rt.infer("aerial", S, *a, st, profile=p)
    t, d = synthetic()
    out["ground_synthetic_no_rgb_hypothesis"] = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    for k, v in out.items():
        to_json(v)
        assert v["motion_authorized"] is False and v["registration_validated"] is False, k
    return out


def normalize(o):
    """Gecikme ve arka uc disindaki tum cikti; kutu ve guven ayri tolerans denetimi icin ayrilir."""
    o = {k: v for k, v in o.items() if k not in ("latency_ms", "array_backend")}
    boxes = [(c["bbox_xyxy"], c["confidence"]) for c in o["candidates"]]
    o["candidates"] = [{k: v for k, v in c.items() if k not in ("bbox_xyxy", "confidence")} for c in o["candidates"]]
    return o, boxes


def compare(cur, ref):
    rows, ok_all = {}, True
    for k in ref:
        a, ab = normalize(cur[k])
        b, bb = normalize(ref[k])
        same_struct = a == b
        box_err = max([0.0] + [max(abs(x - y) for x, y in zip(p[0], q[0])) for p, q in zip(ab, bb)])
        conf_err = max([0.0] + [abs((p[1] or 0) - (q[1] or 0)) for p, q in zip(ab, bb)])
        ok = same_struct and len(ab) == len(bb) and box_err <= BOX_TOL and conf_err <= CONF_TOL
        ok_all &= ok
        rows[k] = {"identical_except_box_conf": same_struct, "candidates": len(ab), "reference_candidates": len(bb),
                   "max_box_diff_px": round(box_err, 4), "max_conf_diff": round(conf_err, 6), "ok": ok}
    return ok_all, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-reference", action="store_true")
    ap.add_argument("--latency", type=int, default=0, help="kare basina N tekrar ile gecikme olcumu (0 = yok)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    import onnxruntime as ort
    import PIL
    try:
        import scipy
        scipy_v = scipy.__version__
    except ImportError:
        scipy_v = None
    env = {"python": platform.python_version(), "machine": platform.machine(), "platform": platform.platform(),
           "onnxruntime": ort.__version__, "numpy": np.__version__, "pillow": PIL.__version__, "scipy": scipy_v,
           "array_backend": pr.BACKEND, "ort_providers_available": ort.get_available_providers()}
    print("ENV", json.dumps(env), flush=True)
    rt = PerceptionRuntime(PKG / "config.json")
    cur = cases(rt)
    if a.make_reference:
        REF.write_text(json.dumps({"generated_on": env, "cases": cur}, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
        print("REFERENCE_WRITTEN", REF)
        return 0
    ref = json.loads(REF.read_text(encoding="utf-8"))
    ok, rows = compare(cur, ref["cases"])
    rep = {"environment": env, "reference_generated_on": ref["generated_on"], "behaviour_matches_reference": ok,
           "cases": rows, "tolerance": {"box_px": BOX_TOL, "confidence": CONF_TOL}}
    if scipy_v is not None:
        saved = pr.BACKEND
        pr.BACKEND = "numpy"
        try:
            alt = cases(rt)
        finally:
            pr.BACKEND = saved
        rep["numpy_backend_equals_scipy"] = all(
            {k: v for k, v in alt[c].items() if k not in ("latency_ms", "array_backend")} ==
            {k: v for k, v in cur[c].items() if k not in ("latency_ms", "array_backend")} for c in cur)
    if a.latency > 0:
        st = {"rgb": S, "thermal": S, "depth": S}
        lat = {}
        for name, src, prof in (("ground_validation", "ground", "validation"),
                                ("ground_compatibility", "ground", "compatibility"), ("aerial", "aerial", "validation")):
            f = frame(src)
            for _ in range(3):
                rt.infer(src, S, *f, st, profile=prof)
            v = []
            for _ in range(a.latency):
                t0 = time.perf_counter()
                rt.infer(src, S, *f, st, profile=prof)
                v.append((time.perf_counter() - t0) * 1000)
            lat[name] = {"n": len(v), "p50_ms": round(float(np.percentile(v, 50)), 3),
                         "p95_ms": round(float(np.percentile(v, 95)), 3)}
        rep["latency_on_this_machine"] = {"machine": env["machine"], "values": lat,
                                          "note": "Ayni kare tekrar; yalnizca bu makinenin olcumu."}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("GEMSTONE_CHECK", "OK" if ok else "DIFFERENCES_FOUND", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
