"""R72.2 - Four-view fusion from fresh live sensor data."""

import json
import math
from pathlib import Path
from datetime import datetime

import numpy as np
import r70_2 as thermal

B = Path(__file__).resolve().parent

SESSION = (
    B / "r72_sessions" /
    "20261219_220118_545656"
)

report = json.loads(
    (SESSION / "r72_report.json").read_text()
)

if report["view_count"] != 4:
    raise RuntimeError("INCOMPLETE_FOUR_VIEW")

if report["motion_authorized"] is not False:
    raise RuntimeError("UNSAFE_SESSION")

sources = []

for survey in report["surveys"]:
    offset = float(survey["offset"])
    folder = Path(survey["run"]).resolve()

    if not folder.is_relative_to(B):
        raise RuntimeError("INVALID_SOURCE")

    prefix = "extra_" if offset else ""

    for view in ("aerial", "r50b"):
        path = folder / (view + ".npz")

        with np.load(path, allow_pickle=False) as d:
            depth = d["depth"]
            heat = d["thermal"]

            if depth.shape != (640, 640):
                raise RuntimeError("INVALID_DEPTH")

            if heat.shape != depth.shape:
                raise RuntimeError("INVALID_THERMAL")

            print(
                "SENSOR_OK",
                prefix + view,
                depth.shape,
                "THERMAL_MAX", int(heat.max())
            )

    sources.append((folder, prefix, offset))

dest = SESSION / (
    "fusion_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

dest.mkdir()

# Real thermal/depth fusion.
# No ground truth used for detection.
result = thermal.analyze(sources, dest)

candidates = []

for index, row in enumerate(
    result["candidates"], 1
):
    xyz = np.median(
        row["world_xyz"], axis=0
    ).tolist()

    views = sorted({
        h["view"] for h in row["hits"]
    })

    candidate = {
        "target_id": f"R72-T{index:03d}",
        "world_xyz": xyz,
        "views": views,
        "view_count": len(views),
        "mean_pixels": float(np.mean([
            h["pixels"] for h in row["hits"]
        ])),
        "nearby_candidates": [],
        "victim_confirmed": False,
        "motion_authorized": False
    }

    candidates.append(candidate)

for candidate in candidates:
    for other in candidates:
        if candidate is other:
            continue

        distance = math.dist(
            candidate["world_xyz"],
            other["world_xyz"]
        )

        if distance <= 1.20:
            candidate["nearby_candidates"].append({
                "target_id": other["target_id"],
                "distance_m": round(distance, 4)
            })

    candidate["status"] = (
        "REVIEW_REQUIRED"
        if candidate["nearby_candidates"]
        else "THERMAL_FUSION_SUPPORTED"
    )

output = {
    "schema": "rescue_r72_fusion_v1",
    "mode": "FRESH_LIVE_SENSOR_FUSION",
    "source_session": str(SESSION),
    "candidates": candidates,
    "weak_fragments": result["review"],
    "motion_authorized": False,
    "registration_validated": False,
    "victim_confirmed": False
}

(dest / "r72_candidates.json").write_text(
    json.dumps(output, indent=2)
)

print("\n===== R72 FUSION RESULTS =====")

for candidate in candidates:
    print(
        candidate["target_id"],
        "XYZ", np.round(candidate["world_xyz"], 3),
        "VIEWS", candidate["view_count"],
        "PIXELS", round(candidate["mean_pixels"], 1),
        "STATUS", candidate["status"],
        "NEARBY", candidate["nearby_candidates"]
    )

print("TOTAL_CANDIDATES", len(candidates))
print("WEAK_FRAGMENTS", len(result["review"]))

# Evaluation only, after detection results are frozen.
from score70 import score
score(dest)

print("R72_FUSION_OUTPUT", dest)
print("R72_FUSION_OK")
