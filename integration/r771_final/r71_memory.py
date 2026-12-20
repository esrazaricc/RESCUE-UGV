"""R71 persistent observation memory. Offline, no motion."""

import json
import math
import argparse
import hashlib
from pathlib import Path
from statistics import median
from itertools import combinations

ROOT = Path(__file__).resolve().parent

ASSOCIATION_M = 0.40
NEARBY_REVIEW_M = 1.20

MODEL_HASH = (
    "c504bc1adf775df5c444338e32d61fbc545"
    "ffe32f836eeaaf2cad724d7783427"
)

def load(path):
    return json.loads(path.read_text())

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        data, indent=2,
        ensure_ascii=False,
        allow_nan=False
    ))
    tmp.replace(path)

def xyz_valid(p):
    return (
        isinstance(p, list)
        and len(p) == 3
        and all(isinstance(x, (int, float))
                and math.isfinite(x) for x in p)
    )

def center(points):
    return [
        median([p[i] for p in points])
        for i in range(3)
    ]

def read_candidates(report):
    if report.get("scope") != "THERMAL_DEPTH_ONLY":
        raise ValueError("INVALID_REPLAY_SCOPE")

    targets = []

    for row in report["candidates"]:
        hits = row["hits"]
        points = [h["xyz"] for h in hits]
        views = sorted({h["view"] for h in hits})

        if len(views) < 2:
            continue

        if not all(xyz_valid(p) for p in points):
            raise ValueError("INVALID_COORDINATE")

        pos = center(points)

        spread = max(
            (math.dist(a, b)
             for a, b in combinations(points, 2)),
            default=0.0
        )

        targets.append(dict(
            target_id=None,
            frame="world_candidate",
            world_xyz=pos,
            map_xy=None,
            views=views,
            view_count=len(views),
            mean_pixels=sum(
                h["pixels"] for h in hits
            ) / len(hits),
            spread_m=spread,
            observations=hits,
            vla_evidence=[],
            review_reasons=[],
            nearby=[],
            status="CANDIDATE",
            visited=False,
            victim_confirmed=False,
            motion_authorized=False
        ))

    targets.sort(key=lambda t: tuple(t["world_xyz"]))

    for i, t in enumerate(targets, 1):
        t["target_id"] = f"R71-T{i:03d}"

        if t["spread_m"] > ASSOCIATION_M:
            t["review_reasons"].append(
                "GEOMETRY_SPREAD"
            )

    return targets

def associate(targets, folder, prefix):
    stats = dict(
        frames=0,
        accepted_verify=0,
        linked=0,
        ambiguous=0,
        unmatched=0,
        rejected=0
    )

    path = folder / "decisions.jsonl"

    for line in path.read_text().splitlines():
        r = json.loads(line)
        stats["frames"] += 1

        ack = r.get("manager_ack", {})
        model = r.get("model", {})

        if not (
            ack.get("accepted") is True
            and ack.get("decision") == "VERIFY"
            and r.get("source") == "R70_ONNX"
        ):
            continue

        stats["accepted_verify"] += 1

        if (
            model.get("model_sha256") != MODEL_HASH
            or model.get("raw_action") != "VERIFY"
        ):
            stats["rejected"] += 1
            continue

        selected = model.get("selected_target") or {}
        point = selected.get("warm_xyz")
        track = selected.get("track")

        if (
            not xyz_valid(point)
            or not track
            or track != r.get("selected_track")
            or track != ack.get("target_id")
        ):
            stats["rejected"] += 1
            continue

        view = prefix + selected["view"]

        matches = []

        for t in targets:
            hits = [
                h for h in t["observations"]
                if h["view"] == view
            ]

            if not hits:
                continue

            distance = min(
                math.dist(point, h["xyz"])
                for h in hits
            )

            if distance <= ASSOCIATION_M:
                matches.append((distance, t))

        if len(matches) != 1:
            key = "ambiguous" if matches else "unmatched"
            stats[key] += 1
            continue

        distance, target = matches[0]

        target["vla_evidence"].append(dict(
            run_id=folder.name,
            view=view,
            track=track,
            frame_number=r["n"],
            decision_id=ack.get("decision_id"),
            action="VERIFY",
            model_sha256=MODEL_HASH,
            association_distance_m=distance,
            inference_ms=model.get("inference_ms")
        ))

        stats["linked"] += 1

    return stats

def review(targets):
    for a, b in combinations(targets, 2):
        distance = math.dist(
            a["world_xyz"], b["world_xyz"]
        )

        if distance <= NEARBY_REVIEW_M:
            for t, other in ((a, b), (b, a)):
                t["nearby"].append(dict(
                    target_id=other["target_id"],
                    distance_m=distance
                ))

                t["review_reasons"].append(
                    "NEARBY_CANDIDATE"
                )

    for t in targets:
        evidence = t["vla_evidence"]

        t["vla_verify_count"] = len(evidence)
        t["vla_views"] = sorted({
            e["view"] for e in evidence
        })

        if not evidence:
            t["review_reasons"].append(
                "NO_LINKED_VLA_VERIFY"
            )

        t["review_reasons"] = sorted(
            set(t["review_reasons"])
        )

        t["status"] = (
            "REVIEW_REQUIRED"
            if t["review_reasons"]
            else "VLA_SUPPORTED"
        )

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    args = p.parse_args()

    source = args.replay / "r70.json"
    report = load(source)

    targets = read_candidates(report)

    base_stats = associate(
        targets, args.base, ""
    )

    extra_stats = associate(
        targets, args.extra, "extra_"
    )

    review(targets)

    out = dict(
        schema="rescue_r71_memory_v1",
        mode="OFFLINE_REPLAY",
        status="HOLD",
        motion_authorized=False,
        registration_validated=False,
        target_selection_validated=False,
        temporal_sequence_trained=False,
        source_sha256=hashlib.sha256(
            source.read_bytes()
        ).hexdigest(),
        candidate_count=len(targets),
        confirmed_count=0,
        visited_count=0,
        association_threshold_m=ASSOCIATION_M,
        nearby_review_threshold_m=NEARBY_REVIEW_M,
        base_stats=base_stats,
        extra_stats=extra_stats,
        targets=targets,
        weak_observations=report.get("review", [])
    )

    dest = ROOT / "r71_memory.json"
    save(dest, out)

    print("===== R71 MEMORY =====")
    print("CANDIDATES", len(targets))
    print("BASE", base_stats)
    print("EXTRA", extra_stats)

    for t in targets:
        print(
            t["target_id"],
            "XYZ", [
                round(x, 3)
                for x in t["world_xyz"]
            ],
            "VIEWS", t["view_count"],
            "VLA_VERIFY", t["vla_verify_count"],
            "PIXELS", round(t["mean_pixels"], 1),
            "STATUS", t["status"],
            "REASONS", t["review_reasons"]
        )

    print("MOTION_AUTHORIZED", False)
    print("CONFIRMED", 0)
    print("MEMORY_SAVED", dest)
    print("R71_MEMORY_OK")

if __name__ == "__main__":
    main()
