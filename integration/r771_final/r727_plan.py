import json
import math
import numpy as np
from pathlib import Path
from geometry import read, inspect_path
from registration import rotate
from r70_replan import search

B = Path(__file__).resolve().parent

MEM = B / "r72_sessions/20261219_220118_545656/r72_review.json"
REG = B / "r70_runs/73b978ebd7dc/r70.json"

memory = json.loads(MEM.read_text())
registration = json.loads(REG.read_text())
fit = registration["fit"]

assert fit["preview_ok"] is True
assert abs(fit["yaw"]) <= 2
assert np.linalg.norm(fit["offset"]) <= .3
assert memory["motion_authorized"] is False

seed = list(map(float, (B / "origin.txt").read_text().split()))

assert len(seed) == 3

maps = [
    read(str(B / (name + ".pgm")))
    for name in ("enkaz", "reference", "test")
]

a, b, c = [
    np.frombuffer(m, np.uint8)
    .reshape(640, 640)[::-1] != 254
    for m in maps
]

targets = {}

for t in memory["targets"]:
    xy = (
        rotate(
            np.array([t["world_xyz"][:2]]),
            fit["yaw"]
        )[0] + fit["offset"]
    ).tolist()

    assert np.isfinite(xy).all()

    targets[t["target_id"]] = xy

avoid = list(targets.values())
results = []

print("===== R727 ROUTE PREVIEW =====")
print("ROBOT_START", seed)

for tid in memory["priority_candidates"]:
    xy = targets[tid]

    plan, grid = search(
        a, b | c, seed[:2], xy, avoid
    )

    if not plan:
        print(tid, "NO_SAFE_PATH")
        results.append({
            "target_id": tid,
            "status": "NO_SAFE_PATH"
        })
        continue

    points = plan["points"]
    goal = points[-1] + [plan["yaw_rad"]]

    checks = [
        inspect_path(
            points, seed, goal, m
        )["passed"]
        for m in maps + [grid]
    ]

    length = sum(
        math.dist(u, v)
        for u, v in zip(points, points[1:])
    )

    status = (
        "PATH_OK" if all(checks)
        else "PATH_REVIEW"
    )

    row = {
        "target_id": tid,
        "target_xy": xy,
        "approach_pose": goal,
        "distance_m": round(length, 3),
        "status": status,
        "checks": checks,
        "points": points
    }

    results.append(row)

    print(
        tid, status,
        "DISTANCE", round(length, 2),
        "GOAL", goal
    )

valid = sorted(
    [r for r in results if r["status"] == "PATH_OK"],
    key=lambda r: r["distance_m"]
)

output = {
    "schema": "rescue_r727_preview_v1",
    "seed": seed,
    "fit": fit,
    "registration_validated": False,
    "motion_authorized": False,
    "physical_motion_authorized": False,
    "targets": results,
    "reachable_count": len(valid),
    "nearest_reachable": (
        valid[0]["target_id"] if valid else None
    )
}

out = B / "r727_routes.json"
out.write_text(
    json.dumps(output, indent=2, allow_nan=False)
)

print("REACHABLE", len(valid), "OF", len(results))
print("NEAREST", output["nearest_reachable"])
print("OUTPUT", out)
print("R727_PLAN_OK")
