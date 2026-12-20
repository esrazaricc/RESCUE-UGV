"""R72.4 - Sensor-based review prioritization."""

import json
import math
from pathlib import Path

B = Path(__file__).resolve().parent
S = B / "r72_sessions/20261219_220118_545656"

memory = json.loads(
    (S / "r72_memory.json").read_text()
)

report = json.loads(
    (S / "r72_report.json").read_text()
)

assert memory["motion_authorized"] is False
assert report["motion_authorized"] is False

targets = memory["targets"]

for t in targets:
    t["review_sensor_evidence"] = {}
    t["review_priority"] = (
        "SUPPORTED"
        if t["status"] == "VLA_SUPPORTED"
        else "UNRESOLVED"
    )

for survey in report["surveys"]:

    folder = Path(survey["run"])
    prefix = "extra_" if survey["offset"] else ""

    rows = [
        json.loads(line)
        for line in
        (folder / "decisions.jsonl").read_text().splitlines()
        if line.strip()
    ]

    for row in rows:
        for d in row.get("detections", []):

            xyz = d.get("warm_xyz")

            if not isinstance(xyz, list) or len(xyz) != 3:
                continue

            matches = [
                t for t in targets
                if math.dist(xyz, t["world_xyz"]) <= 0.40
            ]

            if len(matches) != 1:
                continue

            t = matches[0]
            view = prefix + d["view"]

            evidence = t["review_sensor_evidence"]

            if view not in evidence:
                evidence[view] = {
                    "observations": 0,
                    "confidence_available": False,
                    "max_confidence": None
                }

            e = evidence[view]
            e["observations"] += 1

            conf = d.get("confidence")

            if isinstance(conf, (int, float)) and math.isfinite(conf):
                e["confidence_available"] = True

                old = e["max_confidence"]

                e["max_confidence"] = (
                    conf if old is None else max(old, conf)
                )

for t in targets:

    evidence = t["review_sensor_evidence"]

    t["review_metrics"] = {
        "thermal_views": t["view_count"],
        "mean_pixels": t["mean_pixels"],
        "detection_views": len(evidence),
        "confidence_views": sum(
            e["confidence_available"]
            for e in evidence.values()
        )
    }

index = {t["target_id"]: t for t in targets}
groups = []
seen = set()

for t in targets:

    if t["status"] != "REVIEW_REQUIRED":
        continue

    if len(t["nearby"]) != 1:
        continue

    other_id = t["nearby"][0]["target_id"]
    other = index[other_id]

    if other["status"] != "REVIEW_REQUIRED":
        continue

    if len(other["nearby"]) != 1:
        continue

    if other["nearby"][0]["target_id"] != t["target_id"]:
        continue

    key = tuple(sorted([
        t["target_id"], other_id
    ]))

    if key in seen:
        continue

    seen.add(key)

    strong, weak = sorted(
        [t, other],
        key=lambda x: x["mean_pixels"],
        reverse=True
    )

    a = strong["review_metrics"]
    b = weak["review_metrics"]

    ratio = (
        a["mean_pixels"] /
        max(b["mean_pixels"], 1)
    )

    conditions = {
        "pixel_ratio": ratio >= 2.5,
        "thermal_view_advantage":
            a["thermal_views"] > b["thermal_views"],
        "detection_view_advantage":
            a["detection_views"] > b["detection_views"],
        "confidence_support":
            a["confidence_views"] >= 2,
        "secondary_confidence_missing":
            b["confidence_views"] == 0
    }

    prioritized = all(conditions.values())

    if prioritized:
        strong["review_priority"] = "PRIMARY_REVIEW"
        weak["review_priority"] = "SECONDARY_REVIEW"

    groups.append({
        "primary_candidate": strong["target_id"],
        "secondary_candidate": weak["target_id"],
        "distance_m": math.dist(
            strong["world_xyz"],
            weak["world_xyz"]
        ),
        "pixel_ratio": ratio,
        "conditions": conditions,
        "prioritized": prioritized,
        "merged": False,
        "deleted": False,
        "requires_reobservation": True
    })

priority = [
    t["target_id"]
    for t in targets
    if t["review_priority"] in (
        "SUPPORTED", "PRIMARY_REVIEW"
    )
]

secondary = [
    t["target_id"]
    for t in targets
    if t["review_priority"] == "SECONDARY_REVIEW"
]

memory["schema"] = "rescue_r72_review_v1"
memory["review_groups"] = groups
memory["priority_candidates"] = priority
memory["secondary_candidates"] = secondary
memory["motion_authorized"] = False
memory["confirmed_count"] = 0

out = S / "r72_review.json"
tmp = out.with_suffix(".tmp")

tmp.write_text(
    json.dumps(memory, indent=2, allow_nan=False)
)

tmp.replace(out)

print("===== R72.4 REVIEW =====")

for t in targets:
    print(
        t["target_id"],
        t["review_metrics"],
        t["review_priority"]
    )

print("===== REVIEW GROUPS =====")
print(json.dumps(groups, indent=2))

print("TOTAL_MEMORY", len(targets))
print("PRIORITY_COUNT", len(priority))
print("PRIORITY_TARGETS", priority)
print("SECONDARY_COUNT", len(secondary))
print("SECONDARY_TARGETS", secondary)
print("DELETED_TARGETS", 0)
print("MOTION_AUTHORIZED", False)
print("OUTPUT", out)
print("R72_REVIEW_OK")
