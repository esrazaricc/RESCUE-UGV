"""Unit tests for the mission input contract."""

import pytest

from sevde_mission_vla.policy.validation import (
    validate_input,
    ContractError,
)


def valid_input():
    return {
        "schema_version": "1.0",
        "mission_id": "mission_001",
        "stamp_ns": 1000000000,
        "vla": {
            "proposed_action": "VERIFY",
            "score_available": True,
            "action_valid": True,
            "target_id": "victim_01",
        },
        "safety": {
            "stop_requested": False,
            "stop_latched": False,
            "sensors_healthy": True,
            "localization_valid": True,
            "stationary_confirmed": True,
        },
        "navigation": {
            "status": "IDLE",
            "route_failed": False,
            "obstacle_detected": False,
            "arrival_verified": False,
        },
        "perception": {
            "target_id": "victim_01",
            "identity_validated": True,
            "victim_verified": False,
            "viewpoint_insufficient": True,
            "alternative_viewpoint_available": True,
        },
        "mission": {
            "phase": "VERIFYING",
            "active_target_id": "victim_01",
        },
        "history": {
            "previous_action": "VERIFY",
            "previous_result": "INSUFFICIENT_EVIDENCE",
            "reported_targets": [],
        },
    }


def test_valid_input():
    assert validate_input(valid_input()) is True


@pytest.mark.parametrize("section", [
    "vla",
    "safety",
    "navigation",
    "perception",
    "mission",
    "history",
])
def test_missing_section(section):
    data = valid_input()
    del data[section]

    with pytest.raises(ContractError):
        validate_input(data)


@pytest.mark.parametrize("action", [
    "CHANGE_VIEWPOINT",
    "REPLAN",
    "NEXT_VICTIM",
    "INVALID",
    99,
])
def test_invalid_vla_action(action):
    data = valid_input()
    data["vla"]["proposed_action"] = action

    with pytest.raises(ContractError):
        validate_input(data)


@pytest.mark.parametrize("value", [
    "false",
    "true",
    0,
    1,
    None,
])
def test_invalid_safety_type(value):
    data = valid_input()
    data["safety"]["stop_requested"] = value

    with pytest.raises(ContractError):
        validate_input(data)


@pytest.mark.parametrize("stamp", [
    0,
    -1,
    True,
    "1000000000",
    None,
])
def test_invalid_timestamp(stamp):
    data = valid_input()
    data["stamp_ns"] = stamp

    with pytest.raises(ContractError):
        validate_input(data)


def test_duplicate_reported_target():
    data = valid_input()
    data["history"]["reported_targets"] = [
        "victim_01",
        "victim_01",
    ]

    with pytest.raises(ContractError):
        validate_input(data)


def test_invalid_navigation_status():
    data = valid_input()
    data["navigation"]["status"] = "INVALID"

    with pytest.raises(ContractError):
        validate_input(data)


def test_missing_safety_field():
    data = valid_input()
    del data["safety"]["stop_latched"]

    with pytest.raises(ContractError):
        validate_input(data)


def test_missing_valid_proposal():
    data = valid_input()
    data["vla"]["proposed_action"] = None

    with pytest.raises(ContractError):
        validate_input(data)


def test_unavailable_vla_proposal():
    data = valid_input()
    data["vla"]["proposed_action"] = None
    data["vla"]["score_available"] = False
    data["vla"]["action_valid"] = False

    assert validate_input(data) is True


def test_stop_proposal():
    data = valid_input()
    data["vla"]["proposed_action"] = "STOP"

    assert validate_input(data) is True
