"""Unit tests for deterministic REPLAN decisions."""

import pytest

from test_evidence import valid_evidence

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action
from sevde_mission_vla.policy.hold import MissionHold


def recovery_input():
    data = valid_evidence()

    data["mission"]["phase"] = "APPROACHING"

    data["navigation"].update({
        "status": "FAILED",
        "route_failed": True,
        "route_id": "route_001",
        "target_id": "victim_01",
        "cancel_confirmed": True,
        "safe_stop_confirmed": True,
        "obstacle_detected": False,
    })

    data["safety"]["stationary_confirmed"] = True

    return data


def advance_timestamp(data):
    data["stamp_ns"] += 100_000_000

    for section in (
        "vla",
        "safety",
        "navigation",
        "perception",
        "mission",
        "history",
    ):
        data[section]["stamp_ns"] = data["stamp_ns"]


def test_valid_replan():
    fsm = MissionFSM("mission_001")
    result = fsm.evaluate(recovery_input())

    assert result.decision == Action.REPLAN
    assert result.target_id == "victim_01"
    assert result.decision_source.value == "STATE_MACHINE"
    assert result.next_state.value == "REPLAN_REQUESTED"
    assert result.motion_authorized is False
    assert result.requires_supervisor_approval is True
    assert result.stop_latched is False


@pytest.mark.parametrize("section,field", [
    ("navigation", "cancel_confirmed"),
    ("navigation", "safe_stop_confirmed"),
    ("safety", "stationary_confirmed"),
])
def test_replan_requires_safe_stop(section, field):
    data = recovery_input()
    data[section][field] = False

    fsm = MissionFSM("mission_001")
    result = fsm.evaluate(data)

    assert isinstance(result, MissionHold)
    assert result.motion_authorized is False
    assert fsm.stop_latched is False


@pytest.mark.parametrize("status", [
    "EXECUTING",
    "PLANNING",
    "UNKNOWN",
])
def test_replan_requires_inactive_navigation(status):
    data = recovery_input()
    data["navigation"]["status"] = status

    result = MissionFSM("mission_001").evaluate(data)

    assert isinstance(result, MissionHold)
    assert result.motion_authorized is False


@pytest.mark.parametrize("field,value", [
    ("target_id", "victim_99"),
    ("target_id", None),
    ("route_id", None),
])
def test_invalid_recovery_identity(field, value):
    data = recovery_input()
    data["navigation"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True
    assert result.reason_code == "RECOVERY_IDENTITY_INVALID"


@pytest.mark.parametrize("field,value", [
    ("stop_requested", True),
    ("stop_latched", True),
    ("sensors_healthy", False),
    ("localization_valid", False),
])
def test_safety_overrides_replan(field, value):
    data = recovery_input()
    data["safety"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True
    assert result.motion_authorized is False


def test_vla_stop_overrides_replan():
    data = recovery_input()
    data["vla"]["proposed_action"] = "STOP"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_STOP_PROPOSAL"


def test_obstacle_blocks_replan():
    data = recovery_input()
    data["navigation"]["obstacle_detected"] = True

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "UNRESOLVED_OBSTACLE"


def test_hold_to_replan():
    data = recovery_input()
    data["navigation"]["cancel_confirmed"] = False
    data["navigation"]["safe_stop_confirmed"] = False
    data["safety"]["stationary_confirmed"] = False

    fsm = MissionFSM("mission_001")

    first = fsm.evaluate(data)

    assert isinstance(first, MissionHold)
    assert fsm.stop_latched is False

    advance_timestamp(data)

    data["mission"]["phase"] = "WAITING_SAFE_STOP"

    data["navigation"].update({
        "status": "CANCELLED",
        "route_failed": False,
        "cancel_confirmed": True,
        "safe_stop_confirmed": True,
    })

    data["safety"]["stationary_confirmed"] = True

    second = fsm.evaluate(data)

    assert second.decision == Action.REPLAN
    assert second.motion_authorized is False


def test_stop_latch_persists_across_inputs():
    data = recovery_input()
    data["safety"]["stop_requested"] = True

    fsm = MissionFSM("mission_001")

    first = fsm.evaluate(data)

    assert first.decision == Action.STOP

    advance_timestamp(data)

    data["safety"]["stop_requested"] = False
    data["safety"]["stop_latched"] = False

    second = fsm.evaluate(data)

    assert second.decision == Action.STOP
    assert second.stop_latched is True
    assert second.reason_code == "STOP_LATCH_ACTIVE"


def test_repeated_timestamp_rejected():
    data = recovery_input()

    fsm = MissionFSM("mission_001")

    first = fsm.evaluate(data)
    assert first.decision == Action.REPLAN

    second = fsm.evaluate(data)

    assert second.decision == Action.STOP
    assert second.reason_code == "NON_MONOTONIC_TIMESTAMP"
