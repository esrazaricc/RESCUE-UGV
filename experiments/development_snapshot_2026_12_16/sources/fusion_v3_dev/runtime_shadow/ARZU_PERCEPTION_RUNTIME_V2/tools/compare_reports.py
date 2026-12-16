#!/usr/bin/env python3
"""Iki replay raporunu (or. PC Python 3.12 + SciPy ile Python 3.10 + ORT 1.20.1 + SciPy'siz) karsilastirir.
Gecikme, surum ve arka uc alanlari haric tum icerik ayni olmali; kutu/guven farklari ayrica sayisal olarak raporlanir.

Calistirma: python tools/compare_reports.py reports/REPLAY_V2.json <diger>.json
"""
import json
import sys

SKIP = {"latency_ms", "latency_total_ms", "versions", "model_info", "array_backend", "data", "generated_on",
        "environment"}


def walk(a, b, path, diffs, num):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: missing")
                continue
            walk(a[k], b[k], f"{path}.{k}", diffs, num)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: len {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs, num)
    elif isinstance(a, float) and isinstance(b, float) and not isinstance(a, bool):
        if a != b:
            num.append((abs(a - b), path))
    elif a != b:
        diffs.append(f"{path}: {a!r} != {b!r}")


def main():
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    diffs, num = [], []
    walk(a, b, "$", diffs, num)
    num.sort(reverse=True)
    res = {"non_numeric_differences": len(diffs), "examples": diffs[:10], "numeric_differences": len(num),
           "max_numeric_difference": num[0][0] if num else 0.0, "max_numeric_path": num[0][1] if num else None}
    print(json.dumps(res, indent=1))
    return 0 if not diffs else 1


if __name__ == "__main__":
    raise SystemExit(main())
