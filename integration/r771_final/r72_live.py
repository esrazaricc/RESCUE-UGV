"""R72.1 - Sequential four-view live ONNX survey."""

import argparse
import json
import os
import sys
import subprocess
import xml.etree.ElementTree as ET

from pathlib import Path
from datetime import datetime
from types import SimpleNamespace

B = Path(__file__).resolve().parent


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )


def check_safety():
    if (B / "R70_STOP").exists():
        raise RuntimeError("STOP_REQUESTED")

    free = os.statvfs("/mnt/c")
    available = free.f_bavail * free.f_frsize

    if available < 10 * 1024**3:
        raise RuntimeError("WINDOWS_DISK_LOW")


def survey(offset, dest, no_gui):
    import run
    import r70_live as live
    import r71_live as r71

    check_safety()

    if r71.fusion.get("motion_authorized") is not False:
        raise RuntimeError("UNSAFE_FUSION_STATE")

    original_prepare = run.prepare
    original_project = live.project68

    def prepare(src, folder):
        world = original_prepare(src, folder)

        if offset:
            tree = ET.parse(world)

            for name in ("aerial_recon", "r50_b"):
                pose = tree.find(
                    f"world/model[@name='{name}']/pose"
                )

                if pose is None:
                    raise RuntimeError(
                        "CAMERA_POSE_NOT_FOUND: " + name
                    )

                values = pose.text.split()
                values[0] = str(float(values[0]) + offset)
                pose.text = " ".join(values)

            tree.write(
                world,
                encoding="utf-8",
                xml_declaration=True
            )

        return world

    def project(rows, raw, view):
        original_project(rows, raw, view)

        for row in rows:
            if row["view"] != view:
                continue

            for key in ("surface", "warm_xyz"):
                point = row.get(key)

                if point is not None:
                    point[0] += offset

    run.prepare = prepare
    live.project68 = project

    r71.log_path = dest / "filter.jsonl"
    live.pack = r71.pack71

    completed = []

    def finish(folder):
        completed.append(str(folder.resolve()))
        print("R72_NAVIGATION_HOLD", folder, flush=True)

    live.process68 = finish

    print(
        "R72_OFFSET", offset,
        "MOTION_AUTHORIZED", False,
        flush=True
    )

    live.main(SimpleNamespace(
        check=False,
        no_gui=no_gui,
        command=(
            "Enkazı keşfet ve kazazede "
            "adaylarını incele."
        )
    ))

    check_safety()

    if len(completed) != 1:
        raise RuntimeError("INCOMPLETE_SURVEY")

    folder = Path(completed[0])

    records = [
        json.loads(line)
        for line in
        (folder / "decisions.jsonl").read_text().splitlines()
        if line.strip()
    ]

    if not records:
        raise RuntimeError("NO_DECISIONS")

    if records[-1].get("end_reason") not in (
        "VIEW_LIMIT", "SURVEY_END"
    ):
        raise RuntimeError("SURVEY_NOT_COMPLETED")

    views = {}

    for view in ("aerial", "r50b"):
        if not (folder / (view + ".npz")).is_file():
            raise RuntimeError("MISSING_VIEW: " + view)

        frames = [
            r for r in records
            if r["view"] == view
        ]

        if not frames:
            raise RuntimeError("NO_FRAMES: " + view)

        views[view] = {
            "frames": len(frames),
            "model_verify": sum(
                r["model_action"] == "VERIFY"
                for r in frames
            ),
            "accepted_verify": sum(
                r["manager_ack"]["accepted"]
                and r["manager_ack"]["decision"] == "VERIFY"
                and r["source"] == "R70_ONNX"
                for r in frames
            )
        }

    targets = set()

    for line in (dest / "filter.jsonl").read_text().splitlines():
        row = json.loads(line)

        for item in row["accepted"]:
            targets.add(item["memory_target_id"])

    save(dest / "survey.json", {
        "offset": offset,
        "run": str(folder),
        "views": views,
        "observed_eligible_targets": sorted(targets),
        "motion_authorized": False,
        "victim_confirmed": False
    })

    print("R72_SURVEY_OK", offset, views, flush=True)
    print("R72_OBSERVED_TARGETS", sorted(targets), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=float)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    os.chdir(B)
    check_safety()

    if args.offset is not None:
        if args.offset not in (0.0, 6.0) or args.dest is None:
            parser.error("Invalid survey arguments")

        survey(args.offset, args.dest, args.no_gui)
        return

    session = (
        B / "r72_sessions" /
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    session.mkdir(parents=True)

    print("R72_SESSION", session, flush=True)

    surveys = []

    for name, offset in (
        ("base", 0.0),
        ("extra", 6.0)
    ):
        check_safety()

        dest = session / name
        dest.mkdir()

        command = [
            sys.executable,
            "-u",
            str(B / "r72_live.py"),
            "--offset", str(offset),
            "--dest", str(dest)
        ]

        if args.no_gui:
            command.append("--no-gui")

        print("R72_PHASE", name, flush=True)

        subprocess.run(command, check=True)

        surveys.append(json.loads(
            (dest / "survey.json").read_text()
        ))

    targets = sorted({
        target
        for s in surveys
        for target in s["observed_eligible_targets"]
    })

    report = {
        "schema": "rescue_r72_survey_v1",
        "mode": "SEQUENTIAL_LIVE",
        "surveys": surveys,
        "view_count": sum(
            len(s["views"]) for s in surveys
        ),
        "total_model_frames": sum(
            v["frames"]
            for s in surveys
            for v in s["views"].values()
        ),
        "observed_eligible_targets": targets,
        "motion_authorized": False,
        "registration_validated": False,
        "victim_confirmed": False
    }

    save(session / "r72_report.json", report)

    print(json.dumps(report, indent=2))
    print("R72_FOUR_VIEW_OK", session)


if __name__ == "__main__":
    main()
