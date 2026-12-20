"""R71 VLA decision audit. Read-only observation analysis."""

import json
import math
from pathlib import Path
from collections import Counter

from r71_memory import (
    MODEL_HASH,
    ASSOCIATION_M,
    xyz_valid
)

B = Path.cwd()

memory = json.loads(
    (B / "r71_memory.json").read_text()
)

targets = memory["targets"]

sources = [
    (
        "BASE",
        B / "r70_runs/a670ede16816",
        ""
    ),
    (
        "EXTRA",
        B / "r70_extra/view_az7lbwo9/r70_runs/21c1271239e1",
        "extra_"
    )
]

audit = []

for name, folder, prefix in sources:
    reasons = Counter()

    print("\n=====", name, "AUDIT =====")

    for line in (
        folder / "decisions.jsonl"
    ).read_text().splitlines():

        r = json.loads(line)
        ack = r.get("manager_ack", {})
        model = r.get("model", {})

        if not (
            ack.get("accepted") is True
            and ack.get("decision") == "VERIFY"
            and r.get("source") == "R70_ONNX"
        ):
            continue

        s = model.get("selected_target") or {}
        point = s.get("warm_xyz")
        track = s.get("track")
        matches = []
        distances = []

        if model.get("model_sha256") != MODEL_HASH:
            reason = "MODEL_HASH_MISMATCH"

        elif model.get("raw_action") != "VERIFY":
            reason = "ACTION_MISMATCH"

        elif not xyz_valid(point):
            reason = "NO_VALID_THERMAL_XYZ"

        elif not track:
            reason = "MISSING_TRACK"

        elif track != r.get("selected_track"):
            reason = "SELECTED_TRACK_MISMATCH"

        elif track != ack.get("target_id"):
            reason = "MANAGER_TRACK_MISMATCH"

        else:
            view = prefix + s["view"]

            for t in targets:
                hits = [
                    h for h in t["observations"]
                    if h["view"] == view
                ]

                if not hits:
                    continue

                d = min(
                    math.dist(point, h["xyz"])
                    for h in hits
                )

                distances.append(
                    (d, t["target_id"])
                )

                if d <= ASSOCIATION_M:
                    matches.append(t["target_id"])

            if len(matches) == 1:
                reason = "LINKED"
            elif len(matches) > 1:
                reason = "AMBIGUOUS"
            else:
                reason = "UNMATCHED"

        reasons[reason] += 1

        row = dict(
            source=name,
            frame=r.get("n"),
            track=track,
            view=s.get("view"),
            reason=reason,
            warm_xyz=point,
            warm_fraction=s.get("warm_fraction"),
            confidence=s.get("confidence"),
            matches=matches,
            nearest=sorted(distances)[:3]
        )

        audit.append(row)

        if reason != "LINKED":
            print(json.dumps(
                row, ensure_ascii=False
            ))

    print("SUMMARY", dict(reasons))

print("\n===== TARGET EVIDENCE =====")

for t in targets:
    counts = Counter(
        e["view"] for e in t["vla_evidence"]
    )

    print(
        t["target_id"],
        "VLA_VIEWS", dict(counts),
        "SPREAD_M", round(t["spread_m"], 4),
        "STATUS", t["status"]
    )

print("\n===== NEARBY CANDIDATES =====")

for t in targets:
    if not t["nearby"]:
        continue

    print(
        t["target_id"],
        "NEARBY", t["nearby"],
        "PIXELS", t["mean_pixels"],
        "VLA_COUNT", t["vla_verify_count"]
    )

out = dict(
    schema="rescue_r71_audit_v1",
    motion_authorized=False,
    decisions=audit
)

(B / "r71_audit.json").write_text(
    json.dumps(
        out, indent=2,
        ensure_ascii=False,
        allow_nan=False
    )
)

print("\nR71_AUDIT_OK")
