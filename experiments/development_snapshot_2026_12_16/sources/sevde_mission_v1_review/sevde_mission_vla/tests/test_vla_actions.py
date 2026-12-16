"""Tests for guarded VLA action proposals."""

import pytest

from test_evidence import valid_evidence
from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action


def action_input(action):
    data = valid_evidence()

    data["vla"]["proposed_action"] = action

    data["perception"].update({
        "viewpoint_insufficient": False,
        "alternative_viewpoint_available": False,
        "victim_verified": True,
        "target_location_validated": True,
    })

    data["history"]["previous_result"] = "SUCCESS"

    if action == "EXPLORE":
        data["mission"]["phase"] = "IDLE"
        data["mission"]["active_target_id"] = None
        data["vla"]["target_id"] = None

    elif action == "VERIFY":
        data["mission"]["phase"] = "EXPLORING"
        data["mission"]["active_target_id"] = None
        data["perception"]["victim_verified"] = False

    elif action == "APPROACH":
        data["mission"]["phase"] = "VERIFYING"

    elif action == "REPORT":
        data["mission"]["phase"] = "APPROACHING"

        data["navigation"].update({
            "status": "SUCCEEDED",
            "arrival_verified": True,
            "route_id": "route_001",
            "target_id": "victim_01",
        })

    return data


@pytest.mark.parametrize("action,next_state", [
    ("EXPLORE", "EXPLORING"),
    ("VERIFY", "VERIFYING"),
    ("APPROACH", "APPROACHING"),
    ("REPORT", "REPORTING"),
])
def test_valid_vla_action(action, next_state):
    data = action_input(action)

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action[action]
    assert result.original_vla_action == Action[action]
    assert result.decision_source.value == "VLA"
    assert result.next_state.value == next_state
    assert result.motion_authorized is False
    assert result.requires_supervisor_approval is True
    assert result.stop_latched is False

    if action == "EXPLORE":
        assert result.target_id is None
    else:
        assert result.target_id == "victim_01"


@pytest.mark.parametrize("field", [
    "score_available",
    "action_valid",
])
def test_invalid_vla_proposal(field):
    data = action_input("VERIFY")
    data["vla"][field] = False

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_PROPOSAL_UNAVAILABLE"


def test_missing_vla_proposal():
    data = action_input("VERIFY")
    data["vla"]["proposed_action"] = None
    data["vla"]["score_available"] = False

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_PROPOSAL_UNAVAILABLE"


def test_explore_cannot_abandon_active_target():
    data = action_input("EXPLORE")
    data["mission"]["active_target_id"] = "victim_01"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "UNFINISHED_ACTIVE_TARGET"


def test_explore_target_conflict():
    data = action_input("EXPLORE")
    data["vla"]["target_id"] = "victim_01"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "EXPLORE_TARGET_CONFLICT"


@pytest.mark.parametrize("action", [
    "VERIFY", "APPROACH", "REPORT",
])
@pytest.mark.parametrize("section,field,value", [
    ("vla", "target_id", None),
    ("vla", "target_id", "victim_99"),
    ("perception", "identity_validated", False),
])
def test_invalid_target_identity(action, section, field, value):
    data = action_input(action)
    data[section][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_TARGET_INVALID"


@pytest.mark.parametrize("field,value", [
    ("victim_verified", False),
    ("target_location_validated", False),
    ("viewpoint_insufficient", True),
])
def test_approach_requires_verified_evidence(field, value):
    data = action_input("APPROACH")
    data["perception"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "APPROACH_EVIDENCE_INSUFFICIENT"


@pytest.mark.parametrize("field,value", [
    ("arrival_verified", False),
    ("target_id", "victim_99"),
    ("route_id", None),
    ("status", "IDLE"),
])
def test_report_requires_verified_arrival(field, value):
    data = action_input("REPORT")
    data["navigation"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "REPORT_EVIDENCE_INSUFFICIENT"


def test_report_proposal_is_not_completion():
    data = action_input("REPORT")

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.REPORT
    assert result.next_state.value == "REPORTING"
    assert data["history"]["reported_targets"] == []
    assert data["history"]["report_ack"]["confirmed"] is False


@pytest.mark.parametrize("action,phase,reason", [
    ("EXPLORE", "REPORTING", "EXPLORE_STATE_INVALID"),
    ("VERIFY", "APPROACHING", "VERIFY_STATE_INVALID"),
    ("APPROACH", "IDLE", "APPROACH_STATE_INVALID"),
    ("REPORT", "VERIFYING", "REPORT_STATE_INVALID"),
])
def test_invalid_mission_phase(action, phase, reason):
    data = action_input(action)
    data["mission"]["phase"] = phase

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == reason


@pytest.mark.parametrize("action", [
    "EXPLORE", "VERIFY", "APPROACH", "REPORT",
])
def test_stop_latch_overrides_vla(action):
    data = action_input(action)
    data["safety"]["stop_latched"] = True

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True
    assert result.motion_authorized is False


@pytest.mark.parametrize("action", [
    "EXPLORE", "VERIFY", "APPROACH", "REPORT",
])
def test_active_navigation_blocks_vla(action):
    data = action_input(action)
    data["navigation"]["status"] = "EXECUTING"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_UNSAFE_TRANSITION"


@pytest.mark.parametrize("phase", [
    "VIEWPOINT_CHANGE_REQUESTED",
    "REPLAN_REQUESTED",
    "NEXT_VICTIM_REQUESTED",
])
def test_pending_transition_blocks_vla(phase):
    data = action_input("VERIFY")
    data["mission"]["phase"] = phase

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "PENDING_TRANSITION_UNCONFIRMED"


def test_completed_mission_cannot_restart():
    data = action_input("EXPLORE")
    data["mission"]["phase"] = "COMPLETED"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "MISSION_ALREADY_COMPLETED"
