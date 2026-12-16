"""Persistent STOP latch regression tests."""

import sqlite3
import pytest

from test_vla_actions import action_input
from test_replan import recovery_input, advance_timestamp
from test_next_victim import completed_report_input
from test_change_viewpoint import viewpoint_input

from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.policy.contracts import Action
from sevde_mission_vla.memory.stop_store import StopStore


def activate_stop(path):
    fsm = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    data = action_input("EXPLORE")
    data["safety"]["stop_requested"] = True

    result = fsm.evaluate(data)

    assert result.decision == Action.STOP
    assert result.stop_latched is True

    return fsm


def test_clean_store(tmp_path):
    path = tmp_path / "stop.sqlite"
    fsm = MissionFSM("mission_001", stop_store_path=path)

    assert fsm.stop_latched is False
    assert fsm.evaluate(
        action_input("EXPLORE")
    ).decision == Action.EXPLORE


def test_restart_restores_stop(tmp_path):
    path = tmp_path / "stop.sqlite"

    activate_stop(path)

    restarted = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    assert restarted.stop_latched is True

    result = restarted.evaluate(action_input("EXPLORE"))

    assert result.decision == Action.STOP
    assert result.reason_code == "STOP_LATCH_ACTIVE"


@pytest.mark.parametrize("factory", [
    recovery_input,
    completed_report_input,
    viewpoint_input,
])
def test_restart_blocks_new_actions(tmp_path, factory):
    path = tmp_path / "stop.sqlite"

    activate_stop(path)

    restarted = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    result = restarted.evaluate(factory())

    assert result.decision == Action.STOP
    assert result.motion_authorized is False


def test_invalid_input_persists_stop(tmp_path):
    path = tmp_path / "stop.sqlite"

    fsm = MissionFSM("mission_001", stop_store_path=path)

    assert fsm.evaluate({}).decision == Action.STOP

    restarted = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    assert restarted.stop_latched is True


def test_corrupted_storage_fails_closed(tmp_path):
    path = tmp_path / "stop.sqlite"
    path.write_text("corrupted database")

    fsm = MissionFSM("mission_001", stop_store_path=path)

    result = fsm.evaluate(action_input("EXPLORE"))

    assert result.decision == Action.STOP
    assert result.reason_code == "STOP_STORAGE_FAILURE"


def test_missing_parent_fails_closed(tmp_path):
    path = tmp_path / "missing" / "stop.sqlite"

    fsm = MissionFSM("mission_001", stop_store_path=path)

    result = fsm.evaluate(action_input("EXPLORE"))

    assert result.decision == Action.STOP
    assert result.motion_authorized is False


def test_storage_failure_during_runtime(tmp_path):
    path = tmp_path / "stop.sqlite"

    fsm = MissionFSM("mission_001", stop_store_path=path)

    path.unlink()
    path.write_text("corrupted database")

    result = fsm.evaluate(action_input("EXPLORE"))

    assert result.decision == Action.STOP
    assert result.reason_code == "STOP_STORAGE_FAILURE"


def test_first_stop_reason_preserved(tmp_path):
    path = tmp_path / "stop.sqlite"

    store = StopStore(path)

    store.latch("mission_001", 100, "FIRST_STOP")
    store.latch("mission_001", 200, "SECOND_STOP")

    with sqlite3.connect(path) as db:
        row = db.execute(
            """
            SELECT stamp_ns, reason_code
            FROM stop_latches
            WHERE mission_id = ?
            """,
            ("mission_001",),
        ).fetchone()

    assert row == (100, "FIRST_STOP")


def test_other_instance_observes_stop(tmp_path):
    path = tmp_path / "stop.sqlite"

    first = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    second = MissionFSM(
        "mission_001",
        stop_store_path=path,
    )

    data = action_input("EXPLORE")

    assert second.evaluate(data).decision == Action.EXPLORE

    data["safety"]["stop_requested"] = True

    assert first.evaluate(data).decision == Action.STOP

    advance_timestamp(data)
    data["safety"]["stop_requested"] = False

    assert second.evaluate(data).decision == Action.STOP
