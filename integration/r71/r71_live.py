"""R71 live ONNX target selection experiment."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import r70_live as live

B = Path(__file__).resolve().parent

fusion = json.loads(
    (B / "r71_fusion.json").read_text()
)

eligible = fusion["eligible"]
review = fusion["review"]
all_targets = eligible + review

eligible_ids = {
    t["target_id"] for t in eligible
}

original_pack = live.pack

stats = Counter()

log_path = B / "r71_live_filter.jsonl"

def pack71(v, g, a, gn, an, cmd, rows):
    accepted = []
    rejected = []
    used = set()

    for row in rows:
        point = row.get("warm_xyz")

        if (
            not isinstance(point, (list, tuple))
            or len(point) != 3
            or not all(math.isfinite(x) for x in point)
        ):
            rejected.append(dict(
                track=row.get("track"),
                reason="NO_VALID_THERMAL_XYZ"
            ))
            continue

        matches = [
            t for t in all_targets
            if math.dist(
                point, t["world_xyz"]
            ) <= 0.40
        ]

        if len(matches) != 1:
            rejected.append(dict(
                track=row.get("track"),
                reason="NO_UNIQUE_MEMORY_MATCH"
            ))
            continue

        target = matches[0]
        tid = target["target_id"]

        if tid not in eligible_ids:
            rejected.append(dict(
                track=row.get("track"),
                target_id=tid,
                reason="REVIEW_REQUIRED"
            ))
            continue

        if tid in used:
            rejected.append(dict(
                track=row.get("track"),
                target_id=tid,
                reason="DUPLICATE_CURRENT_TARGET"
            ))
            continue

        used.add(tid)

        accepted.append(dict(
            row,
            memory_target_id=tid
        ))

    stats["frames"] += 1
    stats["accepted_rows"] += len(accepted)
    stats["rejected_rows"] += len(rejected)

    record = dict(
        frame=stats["frames"],
        stamp_ns=an,
        accepted=[
            dict(
                track=r["track"],
                memory_target_id=r["memory_target_id"],
                warm_xyz=r["warm_xyz"]
            )
            for r in accepted
        ],
        rejected=rejected,
        motion_authorized=False
    )

    with log_path.open("a") as f:
        f.write(json.dumps(record) + "\n")

    print(
        "R71_FILTER",
        "FRAME", stats["frames"],
        "ACCEPTED", len(accepted),
        "REJECTED", len(rejected),
        "TARGETS", sorted(used),
        flush=True
    )

    return original_pack(
        v, g, a, gn, an, cmd, accepted
    )

def preview_disabled(folder):
    print(
        "R71_NAVIGATION_HOLD",
        "RUN", folder,
        flush=True
    )

def main():
    if fusion.get("motion_authorized") is not False:
        raise RuntimeError("UNSAFE_FUSION_STATE")

    if log_path.exists():
        log_path.unlink()

    live.pack = pack71
    live.process68 = preview_disabled

    print("===== R71 LIVE ONNX =====")
    print("ELIGIBLE_IDS", sorted(eligible_ids))
    print("MOTION_AUTHORIZED", False)

    try:
        live.main(SimpleNamespace(
            check=False,
            no_gui=False,
            command=(
                "Enkazı keşfet ve kazazede "
                "adaylarını incele."
            )
        ))
    finally:
        print("R71_LIVE_STATS", dict(stats))
        print("R71_FILTER_LOG", log_path)
        print("R71_LIVE_END")

if __name__ == "__main__":
    main()
