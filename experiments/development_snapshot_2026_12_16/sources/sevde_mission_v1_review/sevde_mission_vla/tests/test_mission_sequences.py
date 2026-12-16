"""Sequential mission regression tests."""

import pytest

from test_replan import recovery_input, advance_timestamp
from test_next_victim import completed_report_input
from test_change_viewpoint import viewpoint_input
from test_vla_actions import action_input

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action
from sevde_mission_vla.policy.hold import MissionHold


def assert_hold(result, reason):
    assert isinstance(result, MissionHold)
    assert result.reason_code == reason
    assert result.motion_authorized is False
    assert result.requires_supervisor_approval is True


def test_duplicate_replan_blocked():
    fsm = MissionFSM("mission_001")
    data = recovery_input()

    assert fsm.evaluate(data).decision == Action.REPLAN

    advance_timestamp(data)

    result = fsm.evaluate(data)
    assert_hold(result, "WAITING_PLAN_ACK")


def test_new_route_without_ack():
    fsm = MissionFSM("mission_001")
    data = recovery_input()

    assert fsm.evaluate(data).decision == Action.REPLAN

    advance_timestamp(data)

    data["navigation"].update({
        "status": "IDLE",
        "route_failed": False,
        "route_id": "route_002",
    })

    assert_hold(fsm.evaluate(data), "WAITING_PLAN_ACK")


def replacement_ack(data, request_stamp):
    data["navigation"].update({
        "status": "IDLE",
        "route_failed": False,
        "route_id": "route_002",
        "plan_ack": {
            "confirmed": True,
            "target_id": "victim_01",
            "failed_route_id": "route_001",
            "new_route_id": "route_002",
            "request_stamp_ns": request_stamp,
            "ack_stamp_ns": data["stamp_ns"],
        },
    })


def test_replan_complete_and_resume():
    fsm = MissionFSM("mission_001")
    data = recovery_input()

    request_stamp = data["stamp_ns"]

    assert fsm.evaluate(data).decision == Action.REPLAN

    advance_timestamp(data)
    replacement_ack(data, request_stamp)

    result = fsm.evaluate(data)

    assert_hold(result, "REPLAN_CONFIRMED")
    assert result.next_state.value == "APPROACHING"

    advance_timestamp(data)
    del data["navigation"]["plan_ack"]

    data["mission"]["phase"] = "APPROACHING"
    data["vla"]["proposed_action"] = "APPROACH"

    data["perception"].update({
        "victim_verified": True,
        "target_location_validated": True,
        "viewpoint_insufficient": False,
    })

    assert fsm.evaluate(data).decision == Action.APPROACH


def test_retired_route_replay():
    fsm = MissionFSM("mission_001")
    data = recovery_input()
    request_stamp = data["stamp_ns"]

    assert fsm.evaluate(data).decision == Action.REPLAN

    advance_timestamp(data)
    replacement_ack(data, request_stamp)

    assert_hold(fsm.evaluate(data), "REPLAN_CONFIRMED")

    advance_timestamp(data)
    del data["navigation"]["plan_ack"]

    data["navigation"].update({
        "status": "FAILED",
        "route_failed": True,
        "route_id": "route_001",
    })

    result = fsm.evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "RETIRED_ROUTE_REPLAY"


@pytest.mark.parametrize("field,value", [
    ("confirmed", False),
    ("target_id", "victim_99"),
    ("failed_route_id", "route_999"),
    ("request_stamp_ns", 1),
    ("ack_stamp_ns", 99_000_000_000),
])
def test_invalid_replacement_ack(field, value):
    fsm = MissionFSM("mission_001")
    data = recovery_input()
    request_stamp = data["stamp_ns"]

    assert fsm.evaluate(data).decision == Action.REPLAN

    advance_timestamp(data)
    replacement_ack(data, request_stamp)

    data["navigation"]["plan_ack"][field] = value

    result = fsm.evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True


@pytest.mark.parametrize("field,value", [
    ("previous_action", "VERIFY"),
    ("previous_result", "FAILURE"),
    ("previous_result", "UNKNOWN"),
])
def test_invalid_report_history(field, value):
    data = completed_report_input()
    data["history"][field] = value

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "REPORT_CONTEXT_INVALID"


def test_duplicate_viewpoint_blocked():
    fsm = MissionFSM("mission_001")
    data = viewpoint_input()

    assert fsm.evaluate(data).decision == Action.CHANGE_VIEWPOINT

    advance_timestamp(data)

    assert_hold(
        fsm.evaluate(data),
        "WAITING_VIEWPOINT_ACK",
    )


def test_viewpoint_acknowledgement():
    fsm = MissionFSM("mission_001")
    data = viewpoint_input()

    request_stamp = data["stamp_ns"]

    assert fsm.evaluate(data).decision == Action.CHANGE_VIEWPOINT

    advance_timestamp(data)

    data["history"]["viewpoint_ack"] = {
        "confirmed": True,
        "target_id": "victim_01",
        "request_stamp_ns": request_stamp,
        "stamp_ns": data["stamp_ns"],
    }

    result = fsm.evaluate(data)

    assert_hold(result, "VIEWPOINT_CONFIRMED")
    assert result.next_state.value == "VERIFYING"


def test_stop_overrides_pending_viewpoint():
    fsm = MissionFSM("mission_001")
    data = viewpoint_input()

    assert fsm.evaluate(data).decision == Action.CHANGE_VIEWPOINT

    advance_timestamp(data)
    data["safety"]["stop_requested"] = True

    assert fsm.evaluate(data).decision == Action.STOP


@pytest.mark.parametrize("factory", [
    recovery_input,
    completed_report_input,
    viewpoint_input,
])
def test_completed_mission_blocks_transitions(factory):
    data = factory()
    data["mission"]["phase"] = "COMPLETED"

    result = MissionFSM("mission_001").evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "MISSION_ALREADY_COMPLETED"


def test_completed_mission_cannot_be_reopened():
    fsm = MissionFSM("mission_001")
    data = action_input("EXPLORE")

    data["mission"]["phase"] = "COMPLETED"

    assert fsm.evaluate(data).decision == Action.STOP

    advance_timestamp(data)
    data["mission"]["phase"] = "IDLE"

    assert fsm.evaluate(data).decision == Action.STOP
