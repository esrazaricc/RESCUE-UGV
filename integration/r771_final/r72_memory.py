"""R72.3 - Persistent mission memory update."""

import json
import math
import hashlib
from pathlib import Path
from collections import Counter

B = Path(__file__).resolve().parent

SESSION = B / "r72_sessions/20261219_220118_545656"
FUSION = SESSION / "fusion_20261219_220450"

MODEL_HASH = (
    "c504bc1adf775df5c444338e32d61fbc"
    "545ffe32f836eeaaf2cad724d7783427"
)

ASSOCIATION = 0.40
REVIEW_RADIUS = 1.20


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def valid_xyz(x):
    return (
        isinstance(x, list)
        and len(x) == 3
        and all(
            isinstance(v, (int, float))
            and math.isfinite(v)
            for v in x
        )
    )


def distance(a, b):
    return math.dist(a, b)


def associate(xyz, targets):
    if not valid_xyz(xyz):
        return None, None

    matches = [
        (distance(xyz, t["world_xyz"]), t)
        for t in targets
        if valid_xyz(t["world_xyz"])
        and distance(xyz, t["world_xyz"]) <= ASSOCIATION
    ]

    if len(matches) != 1:
        return None, None

    return matches[0][1], matches[0][0]


previous = load(B / "r71_memory.json")
survey = load(SESSION / "r72_report.json")
fusion = load(FUSION / "r72_candidates.json")

for document in (previous, survey, fusion):
    require(
        document.get("motion_authorized") is False,
        "UNSAFE_INPUT"
    )

require(survey["view_count"] == 4, "INCOMPLETE_SURVEY")

model_path = B / "vla/rescue_vla_masked_initial_v2.onnx"

require(
    hashlib.sha256(model_path.read_bytes()).hexdigest()
    == MODEL_HASH,
    "MODEL_HASH_MISMATCH"
)

targets = previous["targets"]
old_targets = list(targets)
mapping = {}
used = set()
pending = []

for candidate in fusion["candidates"]:

    target, delta = associate(
        candidate["world_xyz"],
        old_targets
    )

    if target is None:
        pending.append(candidate)
        continue

    tid = target["target_id"]

    require(tid not in used, "DUPLICATE_ASSOCIATION")
    used.add(tid)

    mapping[candidate["target_id"]] = tid

    target["previous_world_xyz"] = target["world_xyz"]
    target["world_xyz"] = candidate["world_xyz"]
    target["views"] = candidate["views"]
    target["view_count"] = candidate["view_count"]
    target["mean_pixels"] = candidate["mean_pixels"]
    target["latest_fusion_id"] = candidate["target_id"]
    target["association_distance_m"] = delta
    target["fresh_observed"] = True
    target["fresh_vla_evidence"] = []
    target["fresh_filter_observations"] = []

for target in targets:
    if target["target_id"] not in used:
        target["fresh_observed"] = False

    target.setdefault("fresh_vla_evidence", [])
    target.setdefault("fresh_filter_observations", [])

    target["motion_authorized"] = False
    target["victim_confirmed"] = False
    target["visited"] = False
    target["map_xy"] = None

index = {t["target_id"]: t for t in targets}

stats = Counter()
rejected = []
seen = set()

for entry in survey["surveys"]:

    folder = Path(entry["run"])
    offset = float(entry["offset"])
    prefix = "extra_" if offset else ""
    name = "extra" if offset else "base"

    decisions = rows(folder / "decisions.jsonl")
    filters = rows(SESSION / name / "filter.jsonl")

    filter_index = {
        row["frame"]: row
        for row in filters
    }

    require(
        len(filter_index) == len(filters),
        "DUPLICATE_FILTER_FRAME"
    )

    for row in decisions:

        stats["model_frames"] += 1

        require(
            row.get("motion_authorized") is False,
            "UNSAFE_DECISION"
        )

        model = row.get("model") or {}

        require(
            model.get("model_sha256") == MODEL_HASH,
            "INVALID_MODEL_RECORD"
        )

        if row.get("model_action") == "VERIFY":
            stats["model_verify"] += 1

        frame = row["n"]
        view = prefix + row["view"]

        filtered = filter_index.get(frame, {})

        for observation in filtered.get("accepted", []):

            tid = observation.get("memory_target_id")

            if tid not in index:
                continue

            target = index[tid]

            match, delta = associate(
                observation.get("warm_xyz"),
                targets
            )

            if match is None or match["target_id"] != tid:
                continue

            target["fresh_filter_observations"].append({
                "run_id": folder.name,
                "frame_number": frame,
                "view": view,
                "track": observation["track"],
                "world_xyz": observation["warm_xyz"],
                "association_distance_m": delta
            })

            stats["linked_filter_observations"] += 1

        ack = row.get("manager_ack") or {}

        if not (
            row.get("source") == "R70_ONNX"
            and ack.get("accepted") is True
            and ack.get("decision") == "VERIFY"
        ):
            continue

        stats["accepted_verify"] += 1

        selected = model.get("selected_target") or {}
        tid = selected.get("memory_target_id")
        track = selected.get("track")
        decision_id = ack.get("decision_id")

        match, delta = associate(
            selected.get("warm_xyz"),
            targets
        )

        filter_match = [
            item for item in filtered.get("accepted", [])
            if item.get("track") == track
            and item.get("memory_target_id") == tid
        ]

        valid = (
            tid in index
            and match is not None
            and match["target_id"] == tid
            and model.get("raw_action") == "VERIFY"
            and ack.get("source") == "R70_ONNX"
            and ack.get("target_id") == track
            and row.get("selected_track") == track
            and selected.get("view") == row["view"]
            and selected.get("stamp") == row.get("an")
            and len(filter_match) == 1
            and bool(decision_id)
        )

        if not valid:
            stats["rejected_verify"] += 1
            rejected.append({
                "run_id": folder.name,
                "frame": frame,
                "target_id": tid,
                "reason": "EVIDENCE_MISMATCH"
            })
            continue

        key = (folder.name, decision_id)

        if key in seen:
            stats["duplicate_verify"] += 1
            continue

        seen.add(key)

        evidence = {
            "run_id": folder.name,
            "view": view,
            "track": track,
            "frame_number": frame,
            "decision_id": decision_id,
            "action": "VERIFY",
            "model_sha256": MODEL_HASH,
            "association_distance_m": delta,
            "inference_ms": model.get("inference_ms"),
            "world_xyz": selected["warm_xyz"]
        }

        target = index[tid]

        target["fresh_vla_evidence"].append(evidence)

        history = target.setdefault("vla_evidence", [])

        if not any(
            e.get("run_id") == folder.name
            and e.get("decision_id") == decision_id
            for e in history
        ):
            history.append(evidence)

        stats["linked_verify"] += 1


for target in targets:

    nearby = []

    for other in targets:

        if other is target:
            continue

        delta = distance(
            target["world_xyz"],
            other["world_xyz"]
        )

        if delta <= REVIEW_RADIUS:
            nearby.append({
                "target_id": other["target_id"],
                "distance_m": round(delta, 4)
            })

    target["nearby"] = nearby

    fresh = target["fresh_vla_evidence"]

    target["fresh_vla_verify_count"] = len(fresh)
    target["fresh_vla_views"] = sorted({
        e["view"] for e in fresh
    })

    target["vla_verify_count"] = len(
        target["vla_evidence"]
    )

    target["vla_views"] = sorted({
        e["view"] for e in target["vla_evidence"]
    })

    reasons = set(target.get("review_reasons", []))

    if nearby:
        reasons.add("NEARBY_CANDIDATE")

    if not target["fresh_observed"]:
        reasons.add("NOT_REOBSERVED")

    if not fresh:
        reasons.add("NO_FRESH_VLA_VERIFY")

    target["review_reasons"] = sorted(reasons)

    target["status"] = (
        "REVIEW_REQUIRED" if reasons
        else "VLA_SUPPORTED"
    )


result = {
    "schema": "rescue_r72_memory_v1",
    "mode": "POST_SURVEY_MEMORY_UPDATE",
    "status": "HOLD",
    "source_session": str(SESSION),
    "candidate_count": len(targets),
    "motion_authorized": False,
    "registration_validated": False,
    "target_selection_validated": False,
    "temporal_sequence_trained": False,
    "confirmed_count": 0,
    "visited_count": 0,
    "mapping": mapping,
    "stats": dict(stats),
    "targets": targets,
    "pending_new_candidates": pending,
    "rejected_evidence": rejected,
    "weak_observations": fusion["weak_fragments"]
}

out = SESSION / "r72_memory.json"
tmp = out.with_suffix(".tmp")

tmp.write_text(
    json.dumps(result, indent=2, allow_nan=False)
)

tmp.replace(out)

print("\n===== R72.3 MEMORY =====")

print("STATS", dict(stats))

for source, target in mapping.items():
    print("MAPPING", source, "->", target)

for target in targets:
    print(
        target["target_id"],
        "FRESH_VERIFY", target["fresh_vla_verify_count"],
        "TOTAL_VERIFY", target["vla_verify_count"],
        "VIEWS", target["fresh_vla_views"],
        "STATUS", target["status"],
        "REASONS", target["review_reasons"]
    )

print("PENDING_NEW", len(pending))
print("REJECTED_EVIDENCE", rejected)
print("MOTION_AUTHORIZED", False)
print("MEMORY_SAVED", out)

require(
    stats["linked_verify"] == stats["accepted_verify"],
    "VERIFY_AUDIT_REQUIRED"
)

require(not pending, "NEW_CANDIDATE_REVIEW_REQUIRED")

print("R72_MEMORY_OK")
