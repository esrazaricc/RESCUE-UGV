"""Unit tests for deterministic NEXT_VICTIM decisions."""

import pytest

from test_evidence import valid_evidence
from test_replan import advance_timestamp

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action


def completed_report_input():
    data = valid_evidence()

    data["mission"]["phase"] = "REPORTING"

    data["vla"]["proposed_action"] = "REPORT"

    data["history"]["previous_action"] = "REPORT"
    data["history"]["previous_result"] = "SUCCESS"
    data["history"]["reported_targets"] = ["victim_01"]

    data["history"]["report_ack"] = {
        "confirmed": True,
        "target_id": "victim_01",
        "event_id": "report_001",
        "stamp_ns": data["stamp_ns"],
    }

    return data


def test_valid_next_victim():
    data = completed_report_input()

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.NEXT_VICTIM
    assert result.target_id == "victim_02"
    assert result.decision_source.value == "STATE_MACHINE"
    assert result.next_state.value == "NEXT_VICTIM_REQUESTED"
    assert result.motion_authorized is False
    assert result.requires_supervisor_approval is True
    assert result.stop_latched is False


def test_report_proposal_without_ack():
    data = completed_report_input()

    data["history"]["report_ack"]["confirmed"] = False
    data["history"]["reported_targets"] = []

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.NEXT_VICTIM


def test_report_target_mismatch():
    data = completed_report_input()

    data["history"]["report_ack"]["target_id"] = "victim_99"
    data["history"]["reported_targets"].append("victim_99")

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "REPORT_TARGET_MISMATCH"


def test_missing_active_target():
    data = completed_report_input()
    data["mission"]["active_target_id"] = None

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "REPORT_TARGET_MISMATCH"


@pytest.mark.parametrize("field", [
    "identity_validated",
    "victim_verified",
    "location_validated",
])
def test_unverified_candidate_rejected(field):
    data = completed_report_input()
    data["mission"]["candidates"][0][field] = False

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.NEXT_VICTIM


def test_reported_candidate_rejected():
    data = completed_report_input()
    data["history"]["reported_targets"].append("victim_02")

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.NEXT_VICTIM


def test_current_target_rejected():
    data = completed_report_input()
    data["mission"]["candidates"][0]["target_id"] = "victim_01"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.NEXT_VICTIM


def test_no_candidate():
    data = completed_report_input()
    data["mission"]["candidates"] = []

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision != Action.NEXT_VICTIM


def test_deterministic_candidate_selection():
    data = completed_report_input()

    candidate = data["mission"]["candidates"][0].copy()
    candidate["target_id"] = "victim_03"

    data["mission"]["candidates"].insert(0, candidate)

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.NEXT_VICTIM
    assert result.target_id == "victim_02"


@pytest.mark.parametrize("status", [
    "EXECUTING",
    "PLANNING",
    "UNKNOWN",
])
def test_active_navigation_blocks_transition(status):
    data = completed_report_input()
    data["navigation"]["status"] = status

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "NEXT_VICTIM_UNSAFE_TRANSITION"


@pytest.mark.parametrize("section,field", [
    ("safety", "stationary_confirmed"),
    ("navigation", "safe_stop_confirmed"),
])
def test_safe_stop_required(section, field):
    data = completed_report_input()
    data[section][field] = False

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "NEXT_VICTIM_UNSAFE_TRANSITION"


@pytest.mark.parametrize("field,value", [
    ("stop_requested", True),
    ("stop_latched", True),
    ("sensors_healthy", False),
    ("localization_valid", False),
])
def test_safety_overrides_next_victim(field, value):
    data = completed_report_input()
    data["safety"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True


def test_vla_stop_overrides_next_victim():
    data = completed_report_input()
    data["vla"]["proposed_action"] = "STOP"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "VLA_STOP_PROPOSAL"


def test_replan_overrides_next_victim():
    data = completed_report_input()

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


def test_report_event_cannot_be_reused():
    data = completed_report_input()
    fsm = MissionFSM("mission_001")

    first = fsm.evaluate(data)

    assert first.decision == Action.NEXT_VICTIM

    advance_timestamp(data)

    second = fsm.evaluate(data)

    assert second.decision == Action.STOP
    assert second.reason_code == "REPORT_EVENT_ALREADY_CONSUMED"


def test_stale_report_ack_rejected():
    data = completed_report_input()

    data["history"]["report_ack"]["stamp_ns"] = (
        data["stamp_ns"] - 3_000_000_000
    )

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "INVALID_INPUT"


def test_future_report_ack_rejected():
    data = completed_report_input()

    data["history"]["report_ack"]["stamp_ns"] = (
        data["stamp_ns"] + 1
    )

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "INVALID_INPUT"
