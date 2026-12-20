import json
from pathlib import Path

B = Path(__file__).resolve().parent

routes = json.loads(
    (B / "r727_routes.json").read_text()
)

reachable = {
    r["target_id"]: r
    for r in routes["targets"]
    if r["status"] == "PATH_OK"
}

runs = [
    "6cacd1bb739e",
    "f38c7650f18e"
]

model_hash = (
    "c504bc1adf775df5c444338e32d61fbc"
    "545ffe32f836eeaaf2cad724d7783427"
)

accepted = []

for run in runs:
    p = B / "r70_runs" / run / "decisions.jsonl"

    for line in p.read_text().splitlines():
        if not line.strip():
            continue

        row = json.loads(line)
        ack = row.get("manager_ack") or {}
        model = row.get("model") or {}
        target = model.get("selected_target") or {}

        if not (
            row.get("source") == "R70_ONNX"
            and ack.get("accepted") is True
            and ack.get("decision") == "VERIFY"
            and model.get("raw_action") == "VERIFY"
        ):
            continue

        tid = target.get("memory_target_id")

        if tid not in reachable:
            continue

        accepted.append({
            "target_id": tid,
            "run": run,
            "frame": row["n"],
            "view": row["view"],
            "decision_id": ack["decision_id"],
            "model": model,
            "route": reachable[tid]
        })

if not accepted:
    raise RuntimeError("NO_REACHABLE_VLA_TARGET")

pick = accepted[0]

output = {
    "schema": "rescue_r728_selection_preview_v1",
    "selection_source": "RECORDED_ONNX_VERIFY",
    "fresh_inference": False,
    "selected": pick,
    "motion_authorized": False,
    "physical_motion_authorized": False
}

(B / "r728_selection.json").write_text(
    json.dumps(output, indent=2, allow_nan=False)
)

print("===== R728 VLA SELECTION =====")
print("REACHABLE_TARGETS", sorted(reachable))
print("VLA_TARGET", pick["target_id"])
print("MODEL_ACTION", pick["model"]["raw_action"])
print("DECISION_ID", pick["decision_id"])
print("ROUTE_LENGTH", pick["route"]["distance_m"])
print("APPROACH_POSE", pick["route"]["approach_pose"])
print("MOTION_AUTHORIZED", False)
print("R728_SELECTION_OK")
