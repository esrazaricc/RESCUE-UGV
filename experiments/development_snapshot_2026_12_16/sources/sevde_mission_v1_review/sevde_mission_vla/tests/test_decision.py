"""Unit tests for the mission decision output contract."""

import json
import pytest

from dataclasses import FrozenInstanceError

from sevde_mission_vla.policy.contracts import (
    Action,
    MissionState,
    DecisionSource,
)

from sevde_mission_vla.policy.decision import MissionDecision


def make_decision(**changes):
    data = {
        "mission_id": "mission_001",
        "stamp_ns": 1000000000,
        "decision": Action.CHANGE_VIEWPOINT,
        "decision_source": DecisionSource.STATE_MACHINE,
        "original_vla_action": Action.VERIFY,
        "target_id": "victim_01",
        "reason_code": "INSUFFICIENT_VIEWPOINT_EVIDENCE",
        "reason_detail": "Alternative viewpoint required",
        "previous_state": MissionState.VERIFYING,
        "next_state": MissionState.VIEWPOINT_CHANGE_REQUESTED,
        "stop_latched": False,
    }

    data.update(changes)
    return MissionDecision(**data)


@pytest.mark.parametrize("action", list(Action))
def test_all_action_outputs(action):
    decision = make_decision(
        decision=action,
        stop_latched=(action == Action.STOP),
    )

    output = json.loads(decision.to_json())

    assert output["decision"] == action.name
    assert output["decision_id"] == action.value
    assert output["motion_authorized"] is False
    assert output["requires_supervisor_approval"] is True
    assert output["schema_version"] == "1.0"


@pytest.mark.parametrize(
    "action",
    [a for a in Action if a != Action.STOP],
)
def test_stop_latch_blocks_other_actions(action):
    with pytest.raises(ValueError):
        make_decision(
            decision=action,
            stop_latched=True,
        )


def test_stop_requires_latch():
    with pytest.raises(ValueError):
        make_decision(
            decision=Action.STOP,
            stop_latched=False,
        )


def test_motion_cannot_be_authorized():
    with pytest.raises(TypeError):
        make_decision(motion_authorized=True)


def test_supervisor_cannot_be_bypassed():
    with pytest.raises(TypeError):
        make_decision(
            requires_supervisor_approval=False,
        )


def test_decision_is_immutable():
    decision = make_decision()

    with pytest.raises(FrozenInstanceError):
        decision.motion_authorized = True


def test_invalid_original_vla_action():
    with pytest.raises(ValueError):
        make_decision(
            original_vla_action=Action.REPLAN,
        )


def test_missing_reason_code():
    with pytest.raises(ValueError):
        make_decision(reason_code="")


def test_missing_reason_detail():
    with pytest.raises(ValueError):
        make_decision(reason_detail="")


def test_invalid_timestamp():
    with pytest.raises(ValueError):
        make_decision(stamp_ns=-1)


def test_invalid_mission_id():
    with pytest.raises(ValueError):
        make_decision(mission_id="")


def test_invalid_target_id():
    with pytest.raises(ValueError):
        make_decision(target_id="")


def test_invalid_stop_latch_type():
    with pytest.raises(ValueError):
        make_decision(stop_latched="false")


def test_output_without_vla_proposal():
    decision = make_decision(
        original_vla_action=None,
    )

    assert decision.to_dict()["original_vla_action"] is None


def test_output_without_target():
    decision = make_decision(target_id=None)

    assert decision.to_dict()["target_id"] is None
