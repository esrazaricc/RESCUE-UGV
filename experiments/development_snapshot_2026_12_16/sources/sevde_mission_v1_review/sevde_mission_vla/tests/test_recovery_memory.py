"""Unit tests for navigation recovery memory."""

import pytest

from sevde_mission_vla.memory.recovery import (
    RecoveryMemory,
    RecoveryPhase,
)


def pending_memory():
    memory = RecoveryMemory()
    memory.begin("victim_01", "route_001")
    memory.mark_requested(10_000_000_000)
    return memory


def valid_ack():
    return {
        "target_id": "victim_01",
        "failed_route_id": "route_001",
        "new_route_id": "route_002",
        "request_stamp_ns": 10_000_000_000,
        "ack_stamp_ns": 10_100_000_000,
        "decision_stamp_ns": 10_200_000_000,
        "confirmed": True,
    }


def test_initial_state():
    memory = RecoveryMemory()

    assert memory.pending is False
    assert memory.phase == RecoveryPhase.IDLE
    assert memory.target_id is None
    assert memory.failed_route_id is None


def test_begin_recovery():
    memory = RecoveryMemory()

    assert memory.begin("victim_01", "route_001")
    assert memory.pending is True
    assert memory.phase == RecoveryPhase.WAITING_SAFE_STOP
    assert memory.target_id == "victim_01"
    assert memory.failed_route_id == "route_001"


def test_duplicate_begin():
    memory = RecoveryMemory()

    assert memory.begin("victim_01", "route_001") is True
    assert memory.begin("victim_01", "route_001") is False


@pytest.mark.parametrize("target,route", [
    (None, "route_001"),
    ("", "route_001"),
    ("victim_01", None),
    ("victim_01", ""),
])
def test_invalid_recovery_identity(target, route):
    memory = RecoveryMemory()

    with pytest.raises(ValueError):
        memory.begin(target, route)

    assert memory.pending is False


@pytest.mark.parametrize("target,route", [
    ("victim_99", "route_001"),
    ("victim_01", "route_999"),
])
def test_recovery_identity_conflict(target, route):
    memory = RecoveryMemory()
    memory.begin("victim_01", "route_001")

    with pytest.raises(ValueError):
        memory.begin(target, route)

    assert memory.target_id == "victim_01"
    assert memory.failed_route_id == "route_001"


def test_request_before_recovery():
    memory = RecoveryMemory()

    with pytest.raises(ValueError):
        memory.mark_requested(10_000_000_000)


def test_valid_replan_request():
    memory = pending_memory()

    assert memory.phase == RecoveryPhase.WAITING_PLAN_ACK
    assert memory.request_stamp_ns == 10_000_000_000


def test_duplicate_replan_request():
    memory = pending_memory()

    with pytest.raises(ValueError):
        memory.mark_requested(10_100_000_000)

    assert memory.request_stamp_ns == 10_000_000_000


@pytest.mark.parametrize("stamp", [
    None,
    0,
    -1,
    True,
    "10000000000",
])
def test_invalid_request_timestamp(stamp):
    memory = RecoveryMemory()
    memory.begin("victim_01", "route_001")

    with pytest.raises(ValueError):
        memory.mark_requested(stamp)

    assert memory.phase == RecoveryPhase.WAITING_SAFE_STOP
    assert memory.request_stamp_ns is None


def test_valid_plan_acknowledgement():
    memory = pending_memory()

    assert memory.confirm_plan(**valid_ack()) is True

    assert memory.pending is False
    assert memory.phase == RecoveryPhase.IDLE
    assert memory.target_id is None
    assert memory.failed_route_id is None
    assert memory.request_stamp_ns is None
    assert memory.last_completed_route_id == "route_002"


@pytest.mark.parametrize("field,value", [
    ("confirmed", False),
    ("confirmed", 1),
    ("target_id", "victim_99"),
    ("failed_route_id", "route_999"),
    ("new_route_id", "route_001"),
    ("new_route_id", None),
    ("new_route_id", ""),
    ("request_stamp_ns", 9_000_000_000),
    ("ack_stamp_ns", 9_000_000_000),
    ("ack_stamp_ns", 10_000_000_000),
    ("ack_stamp_ns", 11_000_000_000),
    ("ack_stamp_ns", None),
    ("decision_stamp_ns", None),
])
def test_invalid_ack_preserves_recovery(field, value):
    memory = pending_memory()
    ack = valid_ack()
    ack[field] = value

    with pytest.raises(ValueError):
        memory.confirm_plan(**ack)

    assert memory.pending is True
    assert memory.phase == RecoveryPhase.WAITING_PLAN_ACK
    assert memory.target_id == "victim_01"
    assert memory.failed_route_id == "route_001"
    assert memory.request_stamp_ns == 10_000_000_000
    assert memory.last_completed_route_id is None


def test_ack_without_pending_request():
    memory = RecoveryMemory()

    with pytest.raises(ValueError):
        memory.confirm_plan(**valid_ack())


def test_ack_before_replan_request():
    memory = RecoveryMemory()
    memory.begin("victim_01", "route_001")

    with pytest.raises(ValueError):
        memory.confirm_plan(**valid_ack())

    assert memory.phase == RecoveryPhase.WAITING_SAFE_STOP


def test_duplicate_acknowledgement():
    memory = pending_memory()
    memory.confirm_plan(**valid_ack())

    with pytest.raises(ValueError):
        memory.confirm_plan(**valid_ack())

    assert memory.pending is False


def test_second_recovery_cycle():
    memory = pending_memory()
    memory.confirm_plan(**valid_ack())

    assert memory.begin("victim_01", "route_002")
    memory.mark_requested(20_000_000_000)

    assert memory.confirm_plan(
        target_id="victim_01",
        failed_route_id="route_002",
        new_route_id="route_003",
        request_stamp_ns=20_000_000_000,
        ack_stamp_ns=20_100_000_000,
        decision_stamp_ns=20_200_000_000,
        confirmed=True,
    )

    assert memory.pending is False
    assert memory.last_completed_route_id == "route_003"
