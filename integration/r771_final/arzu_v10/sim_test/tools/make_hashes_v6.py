#!/usr/bin/env python3
"""V6 teslim: model, yapilandirma ve kaynak dosyalarinin SHA-256 ozetleri -> SHA256SUMS.txt ve reports/V6_HASHES.json."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {
    "models": sorted(str(p.relative_to(ROOT)) for p in (ROOT / "models").glob("*.onnx")),
    "configs": ["tracking_config.json", "config.json", "aerial_cascade_config.json", "config/rescue_slam_params.yaml"],
    "source": ["target_tracker.py", "victim_tracker.py", "multimodal_verifier.py", "victim_localizer.py",
               "perception_runtime.py", "npcompat.py", "edge_pipeline.py", "aerial_cascade.py", "edge_inference.py",
               "test_perception.py"],
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out, lines = {}, []
    for g, files in GROUPS.items():
        out[g] = {}
        for f in files:
            p = ROOT / f
            if p.exists():
                out[g][f] = {"sha256": sha(p), "bytes": p.stat().st_size}
                lines.append(f"{out[g][f]['sha256']}  {f}")
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    (ROOT / "reports/V6_HASHES.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
