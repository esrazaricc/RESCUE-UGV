"""Unit tests for deterministic CHANGE_VIEWPOINT decisions."""

import pytest

from test_evidence import valid_evidence
from test_next_victim import completed_report_input

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action


def viewpoint_input():
    data = valid_evidence()

    data["mission"]["phase"] = "VERIFYING"
    data["vla"]["proposed_action"] = "VERIFY"

    data["perception"].update({
        "target_id": "victim_01",
        "identity_validated": True,
        "victim_verified": False,
        "viewpoint_insufficient": True,
        "alternative_viewpoint_available": True,
    })

    data["history"]["previous_action"] = "VERIFY"
    data["history"]["previous_result"] = "INSUFFICIENT_EVIDENCE"

    data["navigation"]["status"] = "IDLE"
    data["navigation"]["safe_stop_confirmed"] = True
    data["safety"]["stationary_confirmed"] = True

    return data


def test_valid_change_viewpoint():
    result = MissionFSM("mission_001").evaluate(
        viewpoint_input()
    )

    assert result.decision == Action.CHANGE_VIEWPOINT
    assert result.target_id == "victim_01"
    assert result.decision_source.value == "STATE_MACHINE"
    assert result.next_state.value == "VIEWPOINT_CHANGE_REQUESTED"
    assert result.motion_authorized is False
    assert result.requires_supervisor_approval is True
    assert result.stop_latched is False


@pytest.mark.parametrize("field,value", [
    ("viewpoint_insufficient", False),
    ("victim_verified", True),
    ("alternative_viewpoint_available", False),
])
def test_viewpoint_evidence_required(field, value):
    data = viewpoint_input()
    data["perception"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.CHANGE_VIEWPOINT


@pytest.mark.parametrize("field,value", [
    ("target_id", "victim_99"),
    ("target_id", None),
    ("identity_validated", False),
])
def test_invalid_viewpoint_identity(field, value):
    data = viewpoint_input()
    data["perception"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VIEWPOINT_TARGET_INVALID"


def test_missing_active_target():
    data = viewpoint_input()
    data["mission"]["active_target_id"] = None

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VIEWPOINT_TARGET_INVALID"


def test_reported_target_rejected():
    data = viewpoint_input()
    data["history"]["reported_targets"] = ["victim_01"]

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VIEWPOINT_TARGET_INVALID"


@pytest.mark.parametrize("phase", [
    "IDLE",
    "EXPLORING",
    "APPROACHING",
    "REPORTING",
])
def test_verification_phase_required(phase):
    data = viewpoint_input()
    data["mission"]["phase"] = phase

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.CHANGE_VIEWPOINT


@pytest.mark.parametrize("field,value", [
    ("previous_action", "EXPLORE"),
    ("previous_action", None),
    ("previous_result", "SUCCESS"),
    ("previous_result", "UNKNOWN"),
])
def test_previous_verification_result_required(field, value):
    data = viewpoint_input()
    data["history"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.CHANGE_VIEWPOINT


@pytest.mark.parametrize("status", [
    "EXECUTING",
    "PLANNING",
    "UNKNOWN",
])
def test_active_navigation_blocks_viewpoint_change(status):
    data = viewpoint_input()
    data["navigation"]["status"] = status

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VIEWPOINT_UNSAFE_TRANSITION"


@pytest.mark.parametrize("section,field", [
    ("safety", "stationary_confirmed"),
    ("navigation", "safe_stop_confirmed"),
])
def test_safe_stop_required(section, field):
    data = viewpoint_input()
    data[section][field] = False

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VIEWPOINT_UNSAFE_TRANSITION"


@pytest.mark.parametrize("field,value", [
    ("stop_requested", True),
    ("stop_latched", True),
    ("sensors_healthy", False),
    ("localization_valid", False),
])
def test_safety_overrides_viewpoint_change(field, value):
    data = viewpoint_input()
    data["safety"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True


def test_vla_stop_overrides_viewpoint_change():
    data = viewpoint_input()
    data["vla"]["proposed_action"] = "STOP"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_STOP_PROPOSAL"


def test_replan_overrides_viewpoint_change():
    data = viewpoint_input()

    data["navigation"].update({
        "status": "FAILED",
        "route_failed": True,
        "route_id": "route_001",
        "target_id": "victim_01",
        "cancel_confirmed": True,
        "safe_stop_confirmed": True,
    })

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.REPLAN


def test_conflicting_report_and_viewpoint_rejected():
    data = completed_report_input()

    # Deliberately overlapping mock conditions.
    data["mission"]["phase"] = "VERIFYING"
    data["history"]["previous_action"] = "VERIFY"
    data["history"]["previous_result"] = "INSUFFICIENT_EVIDENCE"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "REPORT_CONTEXT_INVALID"


@pytest.mark.parametrize("offset", [
    1,
    -3_000_000_000,
])
def test_invalid_perception_timestamp(offset):
    data = viewpoint_input()

    data["perception"]["stamp_ns"] = (
        data["stamp_ns"] + offset
    )

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "INVALID_INPUT"
