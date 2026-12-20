"""R72.5 - Updated mission memory live VLA."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime

B = Path(__file__).resolve().parent

MEMORY = (
    B / "r72_sessions/20261219_220118_545656"
    / "r72_review.json"
)

def load_memory():

    m = json.loads(MEMORY.read_text())

    if m.get("motion_authorized") is not False:
        raise RuntimeError("UNSAFE_MEMORY")

    targets = m["targets"]
    priority = set(m["priority_candidates"])
    secondary = set(m["secondary_candidates"])

    ids = {t["target_id"] for t in targets}

    if priority & secondary:
        raise RuntimeError("OVERLAPPING_TARGETS")

    if not (priority | secondary) <= ids:
        raise RuntimeError("UNKNOWN_TARGET")

    return m, targets, priority


def survey(offset, dest, no_gui):

    import r71_live as r71
    import r72_live as r72

    m, targets, priority = load_memory()

    # Replace memory only in this process.
    # No original files are modified.

    r71.all_targets = targets

    r71.eligible = [
        t for t in targets
        if t["target_id"] in priority
    ]

    r71.review = [
        t for t in targets
        if t["target_id"] not in priority
    ]

    r71.eligible_ids = priority

    r71.stats.clear()

    print("R725_MEMORY_LOADED", MEMORY)
    print("R725_PRIORITY", sorted(priority))
    print("R725_SECONDARY", m["secondary_candidates"])
    print("R725_MOTION_AUTHORIZED", False)

    r72.survey(offset, dest, no_gui)


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--offset", type=float)
    p.add_argument("--dest", type=Path)
    p.add_argument("--no-gui", action="store_true")

    args = p.parse_args()

    m, targets, priority = load_memory()

    if args.offset is not None:

        if args.offset not in (0.0, 6.0):
            p.error("INVALID_OFFSET")

        if args.dest is None:
            p.error("MISSING_DEST")

        survey(
            args.offset,
            args.dest,
            args.no_gui
        )

        return

    session = B / "r725_sessions" / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    session.mkdir(parents=True)

    print("R725_SESSION", session, flush=True)

    results = []
    accepted_targets = set()
    verify_count = 0

    for name, offset in (
        ("base", 0.0),
        ("extra", 6.0)
    ):

        dest = session / name
        dest.mkdir()

        cmd = [
            sys.executable,
            "-u",
            str(B / "r725_live.py"),
            "--offset", str(offset),
            "--dest", str(dest)
        ]

        if args.no_gui:
            cmd.append("--no-gui")

        subprocess.run(cmd, check=True)

        result = json.loads(
            (dest / "survey.json").read_text()
        )

        results.append(result)

        folder = Path(result["run"])

        for line in (
            folder / "decisions.jsonl"
        ).read_text().splitlines():

            if not line.strip():
                continue

            row = json.loads(line)

            if row.get("motion_authorized") is not False:
                raise RuntimeError("UNSAFE_DECISION")

            ack = row.get("manager_ack") or {}

            if not (
                row.get("source") == "R70_ONNX"
                and ack.get("accepted") is True
                and ack.get("decision") == "VERIFY"
            ):
                continue

            selected = (
                (row.get("model") or {})
                .get("selected_target") or {}
            )

            tid = selected.get("memory_target_id")

            if tid not in priority:
                raise RuntimeError(
                    "UNAUTHORIZED_TARGET: " + str(tid)
                )

            accepted_targets.add(tid)
            verify_count += 1

    output = {
        "schema": "rescue_r725_live_v1",
        "source_memory": str(MEMORY),
        "surveys": results,
        "memory_count": len(targets),
        "priority_targets": sorted(priority),
        "verified_action_targets": sorted(accepted_targets),
        "missing_verify_targets": sorted(
            priority - accepted_targets
        ),
        "accepted_verify_count": verify_count,
        "secondary_targets": m["secondary_candidates"],
        "view_count": sum(
            len(s["views"]) for s in results
        ),
        "model_frames": sum(
            v["frames"]
            for s in results
            for v in s["views"].values()
        ),
        "motion_authorized": False,
        "victim_confirmed": False
    }

    out = session / "r725_report.json"

    out.write_text(
        json.dumps(output, indent=2)
    )

    print(json.dumps(output, indent=2))
    print("R725_REPORT", out)
    print("R725_LIVE_OK")


if __name__ == "__main__":
    main()
