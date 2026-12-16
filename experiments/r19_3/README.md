# R19.3 — Aerial-guided frontier planning (simulation only)

Experiment date: 2026-12-16. Status: **plan-only, not deployment-ready**.

## Results

- Six timestamp-matched RGB/thermal/depth captures (0 ms recorded skew); one unique NPZ payload, not six independent observations.
- Three aerial hypotheses (A001–A003), zero confirmed people. A003 is a prioritization hint only: 8.681 m straight-line range, unknown map cell, occluded line of sight.
- Geometry candidate: median nearest-neighbor obstacle error 0.0190 m, P90 0.0733 m, 95.88% within 0.25 m. These are not victim localization errors.
- Robot pose diagnostic: 0.04979 m XY and 0.23974 deg yaw at three timestamps at the same stationary pose. Not an independent or moving localization validation.
- Four of four candidate local frontier routes passed the plan-only Supervisor checks. Lengths 1.510, 1.410, 1.498, 1.203 m; minimum clearance 1.967 m for each. Zero unknown-footprint samples per accepted plan.
- Existing STOP record and task hash remained unchanged, with snapshot match; no resume, no movement authorization. Registration and localization remain unvalidated.

## Contents and provenance

`r193_tools/` contains the four Python scripts from the uploaded experiment archive, unchanged. They are diagnostic scripts, not a standalone or deployment-ready runtime. `evidence/` contains selected recorded JSON results and a derived audit summary; the local path in registration.json was replaced by the archive directory name. Raw NPZ frames, full logs, machine/session identifiers and live task state are not included. Original archive SHA256 and derived per-plan checks are recorded in audit_summary.json.

The scripts depend on the R19 runtime (`registration_geometry_v1.py`, `registration_snapshot_v1.py`, `guidance13.py`, `nav/`), ROS 2 Jazzy/Gazebo and numerical libraries. `plan193.py` expects to be invoked with the runtime root as the current directory and an experiment directory containing the recorded inputs and companion scripts; `session.py` requires the managed simulation environment. The original archive and local runtime are required for replay; the offline branch also expects a map field in streams.json which is absent from this live archive. Do not interpret this package as a turnkey replay. The preserved scripts were syntax-checked, not executed against ROS in the packaging environment.

## Next step

Verify the live managed simulation identity, current pose/map and applicable STOP state before any new motion test. Do not use a fresh state directory to bypass a stop in the same session. Keep provisional aerial hints separate from confirmed map targets and validate registration under independent poses and environments.
