"""Additional evidence validation for mission transitions.

Mock interface only. No robot motion authorization.
"""

from .validation import (
    validate_input,
    require,
    require_dict,
    require_bool,
    require_text,
)

# Provisional mock freshness threshold: 2 seconds.
MAX_EVIDENCE_AGE_NS = 2_000_000_000


def validate_stamp(section, decision_stamp, section_name):
    stamp = section.get("stamp_ns")

    require(
        type(stamp) is int and stamp > 0,
        f"{section_name}: invalid evidence timestamp",
    )

    require(
        stamp <= decision_stamp,
        f"{section_name}: future evidence rejected",
    )

    require(
        decision_stamp - stamp <= MAX_EVIDENCE_AGE_NS,
        f"{section_name}: stale evidence rejected",
    )


def validate_transition_input(data):
    validate_input(data)

    decision_stamp = data["stamp_ns"]

    # Evidence freshness
    for name in (
        "vla",
        "safety",
        "navigation",
        "perception",
        "mission",
        "history",
    ):
        validate_stamp(data[name], decision_stamp, name)

    nav = data["navigation"]
    perception = data["perception"]
    mission = data["mission"]
    history = data["history"]

    # Navigation evidence
    require_bool(nav, "cancel_confirmed")
    require_bool(nav, "safe_stop_confirmed")
    require_text(nav, "target_id", nullable=True)
    require_text(nav, "route_id", nullable=True)

    # Perception evidence
    require_bool(perception, "target_location_validated")

    # Report acknowledgement
    report = require_dict(history, "report_ack")

    require_bool(report, "confirmed")
    require_text(report, "target_id", nullable=True)
    require_text(report, "event_id", nullable=True)

    if report["confirmed"]:
        require_text(report, "target_id")
        require_text(report, "event_id")
        validate_stamp(report, decision_stamp, "report_ack")

        require(
            report["target_id"] in history["reported_targets"],
            "Report acknowledgement missing from history",
        )

    # Candidate targets
    candidates = mission.get("candidates")

    require(
        type(candidates) is list,
        "Candidates must be a list",
    )

    candidate_ids = []

    for candidate in candidates:
        require(
            type(candidate) is dict,
            "Candidate must be an object",
        )

        require_text(candidate, "target_id")
        require_bool(candidate, "identity_validated")
        require_bool(candidate, "victim_verified")
        require_bool(candidate, "location_validated")

        validate_stamp(
            candidate,
            decision_stamp,
            "candidate",
        )

        candidate_ids.append(candidate["target_id"])

    require(
        len(candidate_ids) == len(set(candidate_ids)),
        "Duplicate candidate identity",
    )

    return True
