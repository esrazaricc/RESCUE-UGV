"""Strict validation for the mock mission input contract."""

from .contracts import (
    Action,
    VLA_ACTIONS,
    MissionState,
    NavigationStatus,
    ActionResult,
    SCHEMA_VERSION,
)


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def require_dict(data, key):
    value = data.get(key)
    require(type(value) is dict, f"{key}: object required")
    return value


def require_bool(data, key):
    require(
        type(data.get(key)) is bool,
        f"{key}: boolean required",
    )


def require_text(data, key, nullable=False):
    require(key in data, f"{key}: missing field")
    value = data[key]

    if nullable and value is None:
        return

    require(
        isinstance(value, str) and bool(value.strip()),
        f"{key}: non-empty string required",
    )


def require_enum(data, key, enum_type):
    value = data.get(key)
    require(
        isinstance(value, str)
        and value in {item.value for item in enum_type},
        f"{key}: invalid enum value",
    )


def validate_input(data):
    require(type(data) is dict, "Input must be an object")

    require(
        data.get("schema_version") == SCHEMA_VERSION,
        "Unsupported schema version",
    )

    require_text(data, "mission_id")

    stamp = data.get("stamp_ns")
    require(
        type(stamp) is int and stamp > 0,
        "Invalid timestamp",
    )

    vla = require_dict(data, "vla")
    safety = require_dict(data, "safety")
    nav = require_dict(data, "navigation")
    perception = require_dict(data, "perception")
    mission = require_dict(data, "mission")
    history = require_dict(data, "history")

    # VLA proposal
    require_bool(vla, "score_available")
    require_bool(vla, "action_valid")
    require_text(vla, "target_id", nullable=True)

    require("proposed_action" in vla, "Missing VLA proposal")
    proposal = vla["proposed_action"]

    require(
        proposal is None
        or (
            isinstance(proposal, str)
            and proposal in {a.name for a in VLA_ACTIONS}
        ),
        "Invalid VLA action",
    )

    if vla["score_available"] and vla["action_valid"]:
        require(proposal is not None, "Missing valid proposal")

    # Safety
    for key in (
        "stop_requested",
        "stop_latched",
        "sensors_healthy",
        "localization_valid",
        "stationary_confirmed",
    ):
        require_bool(safety, key)

    # Navigation
    require_enum(nav, "status", NavigationStatus)

    for key in (
        "route_failed",
        "obstacle_detected",
        "arrival_verified",
    ):
        require_bool(nav, key)

    # Perception
    require_text(perception, "target_id", nullable=True)

    for key in (
        "identity_validated",
        "victim_verified",
        "viewpoint_insufficient",
        "alternative_viewpoint_available",
    ):
        require_bool(perception, key)

    # Mission
    require_enum(mission, "phase", MissionState)
    require_text(mission, "active_target_id", nullable=True)

    # History
    require("previous_action" in history, "Missing previous action")
    previous = history["previous_action"]

    require(
        previous is None
        or (
            isinstance(previous, str)
            and previous in Action.__members__
        ),
        "Invalid previous action",
    )

    require_enum(history, "previous_result", ActionResult)

    reported = history.get("reported_targets")

    require(
        type(reported) is list
        and all(
            isinstance(t, str) and bool(t.strip())
            for t in reported
        ),
        "Invalid reported targets",
    )

    require(
        len(reported) == len(set(reported)),
        "Duplicate reported target",
    )

    return True
