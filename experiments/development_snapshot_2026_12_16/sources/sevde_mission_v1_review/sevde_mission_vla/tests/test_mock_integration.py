"""Offline integration and transition acknowledgement tests."""

import pytest

from test_replan import recovery_input, advance_timestamp
from test_next_victim import completed_report_input
from test_vla_actions import action_input

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action
from sevde_mission_vla.policy.hold import MissionHold
from sevde_mission_vla.integration.mock_supervisor import (
    MockSupervisor,
)


def test_mock_never_authorizes_motion():
    supervisor = MockSupervisor()

    assert supervisor.plan(
        "route_001", "victim_01"
    )["motion_authorized"] is False

    assert supervisor.start()["accepted"] is False
    assert supervisor.status()["motion_authorized"] is False
    assert supervisor.cancel()["motion_authorized"] is False

    assert supervisor.verify_arrival(
        "victim_01"
    )["arrival_verified"] is False


def test_mock_stop_blocks_planning():
    supervisor = MockSupervisor()
    fsm = MissionFSM("mission_001")

    data = action_input("EXPLORE")
    data["safety"]["stop_requested"] = True

    decision = fsm.evaluate(data)

    supervisor.observe(decision)

    assert supervisor.stop_latched is True

    with pytest.raises(ValueError):
        supervisor.plan("route_001", "victim_01")

    assert supervisor.start()["accepted"] is False


def test_mock_replan_integration():
    fsm = MissionFSM("mission_001")
    supervisor = MockSupervisor()

    supervisor.plan("route_001", "victim_01")

    data = recovery_input()
    decision = fsm.evaluate(data)

    assert decision.decision == Action.REPLAN

    advance_timestamp(data)

    ack = supervisor.acknowledge_replan(
        decision,
        "route_002",
        data["stamp_ns"],
    )

    data["navigation"].update({
        "status": "IDLE",
        "route_failed": False,
        "route_id": "route_002",
        "plan_ack": ack,
    })

    result = fsm.evaluate(data)

    assert isinstance(result, MissionHold)
    assert result.reason_code == "REPLAN_CONFIRMED"
    assert result.motion_authorized is False


def next_target_sequence():
    fsm = MissionFSM("mission_001")
    data = completed_report_input()

    decision = fsm.evaluate(data)

    assert decision.decision == Action.NEXT_VICTIM

    advance_timestamp(data)

    data["mission"].update({
        "phase": "VERIFYING",
        "active_target_id": "victim_02",
    })

    data["history"]["report_ack"] = {
        "confirmed": False,
        "target_id": None,
        "event_id": None,
    }

    data["history"]["next_target_ack"] = {
        "confirmed": True,
        "old_target_id": "victim_01",
        "new_target_id": "victim_02",
        "request_stamp_ns": decision.stamp_ns,
        "stamp_ns": data["stamp_ns"],
    }

    return fsm, data


def test_next_target_ack():
    fsm, data = next_target_sequence()

    result = fsm.evaluate(data)

    assert isinstance(result, MissionHold)
    assert result.reason_code == "NEXT_TARGET_CONFIRMED"
    assert result.target_id == "victim_02"
    assert result.motion_authorized is False


@pytest.mark.parametrize("field,value", [
    ("confirmed", False),
    ("old_target_id", "victim_99"),
    ("new_target_id", "victim_99"),
    ("request_stamp_ns", 1),
    ("stamp_ns", 99_000_000_000),
])
def test_invalid_next_target_ack(field, value):
    fsm, data = next_target_sequence()
    data["history"]["next_target_ack"][field] = value

    result = fsm.evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "INVALID_NEXT_TARGET_ACK"


def test_next_target_without_ack():
    fsm, data = next_target_sequence()

    del data["history"]["next_target_ack"]

    result = fsm.evaluate(data)

    assert result.decision == Action.STOP
    assert result.reason_code == "NEXT_TARGET_UNCONFIRMED"


def test_stop_overrides_next_target_ack():
    fsm, data = next_target_sequence()

    data["safety"]["stop_requested"] = True

    assert fsm.evaluate(data).decision == Action.STOP
