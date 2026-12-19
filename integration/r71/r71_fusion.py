"""R71 candidate eligibility and observation fusion."""

import json
import math
import hashlib
from pathlib import Path

B = Path(__file__).resolve().parent

MEMORY = B / "r71_memory.json"
AUDIT = B / "r71_audit.json"

MAX_SPREAD = 0.40
MIN_VIEWS = 2
REVIEW_RADIUS = 1.20

memory = json.loads(MEMORY.read_text())
audit = json.loads(AUDIT.read_text())

targets = memory["targets"]

eligible = []
review = []
orphans = []

for t in targets:
    reasons = list(t["review_reasons"])

    if t["view_count"] < MIN_VIEWS:
        reasons.append("INSUFFICIENT_VIEWS")

    if t["spread_m"] > MAX_SPREAD:
        reasons.append("GEOMETRY_UNSTABLE")

    if t["vla_verify_count"] < 1:
        reasons.append("NO_VLA_EVIDENCE")

    if t["visited"]:
        reasons.append("ALREADY_VISITED")

    if t["victim_confirmed"]:
        reasons.append("ALREADY_CONFIRMED")

    row = dict(
        target_id=t["target_id"],
        world_xyz=t["world_xyz"],
        map_xy=None,
        frame="world_candidate",
        views=t["views"],
        view_count=t["view_count"],
        spread_m=t["spread_m"],
        mean_pixels=t["mean_pixels"],
        vla_verify_count=t["vla_verify_count"],
        vla_views=t["vla_views"],
        reasons=sorted(set(reasons)),
        motion_authorized=False,
        victim_confirmed=False
    )

    if reasons:
        row["status"] = "REVIEW_REQUIRED"
        review.append(row)
    else:
        row["status"] = "ELIGIBLE_FOR_VLA_REPLAY"
        eligible.append(row)

for r in audit["decisions"]:
    if r["reason"] != "UNMATCHED":
        continue

    point = r.get("warm_xyz")

    if point is None:
        continue

    nearest = sorted(
        (
            math.dist(point, t["world_xyz"]),
            t["target_id"]
        )
        for t in targets
    )

    related = [
        dict(target_id=tid, distance_m=d)
        for d, tid in nearest
        if d <= REVIEW_RADIUS
    ]

    orphans.append(dict(
        source=r["source"],
        frame=r["frame"],
        track=r["track"],
        world_xyz=point,
        related_candidates=related,
        status="REOBSERVATION_REQUIRED",
        merged=False,
        motion_authorized=False
    ))

out = dict(
    schema="rescue_r71_fusion_v1",
    mode="OFFLINE_REPLAY",
    status="HOLD",
    motion_authorized=False,
    registration_validated=False,
    target_selection_validated=False,
    source_hashes={
        "memory": hashlib.sha256(
            MEMORY.read_bytes()
        ).hexdigest(),
        "audit": hashlib.sha256(
            AUDIT.read_bytes()
        ).hexdigest()
    },
    candidate_count=len(targets),
    eligible_count=len(eligible),
    review_count=len(review),
    orphan_count=len(orphans),
    eligible=eligible,
    review=review,
    orphan_observations=orphans
)

dest = B / "r71_fusion.json"
tmp = dest.with_suffix(".tmp")

tmp.write_text(json.dumps(
    out, indent=2,
    ensure_ascii=False,
    allow_nan=False
))

tmp.replace(dest)

print("===== R71 FUSION =====")
print("CANDIDATES", len(targets))
print("ELIGIBLE", len(eligible))
print("REVIEW", len(review))
print("ORPHANS", len(orphans))

for t in eligible + review:
    print(
        t["target_id"],
        t["status"],
        "VIEWS", t["view_count"],
        "VERIFY", t["vla_verify_count"],
        "REASONS", t["reasons"]
    )

for o in orphans:
    print("ORPHAN", json.dumps(o))

print("MOTION_AUTHORIZED", False)
print("R71_FUSION_OK")
