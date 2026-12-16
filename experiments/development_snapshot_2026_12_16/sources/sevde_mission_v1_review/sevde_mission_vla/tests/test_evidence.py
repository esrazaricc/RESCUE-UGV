"""Tests for transition evidence validation."""

import pytest

from test_validation import valid_input

from sevde_mission_vla.policy.validation import ContractError
from sevde_mission_vla.policy.evidence import (
    validate_transition_input,
    MAX_EVIDENCE_AGE_NS,
)


def valid_evidence():
    data = valid_input()
    stamp = 10_000_000_000
    data["stamp_ns"] = stamp

    for section in (
        "vla",
        "safety",
        "navigation",
        "perception",
        "mission",
        "history",
    ):
        data[section]["stamp_ns"] = stamp

    data["navigation"].update({
        "cancel_confirmed": False,
        "safe_stop_confirmed": True,
        "target_id": "victim_01",
        "route_id": None,
    })

    data["perception"].update({
        "target_location_validated": False,
    })

    data["history"]["report_ack"] = {
        "confirmed": False,
        "target_id": None,
        "event_id": None,
    }

    data["mission"]["candidates"] = [
        {
            "target_id": "victim_02",
            "identity_validated": True,
            "victim_verified": True,
            "location_validated": True,
            "stamp_ns": stamp,
        }
    ]

    return data


def test_valid_evidence():
    assert validate_transition_input(valid_evidence()) is True


@pytest.mark.parametrize("section", [
    "vla",
    "safety",
    "navigation",
    "perception",
    "mission",
    "history",
])
def test_future_evidence(section):
    data = valid_evidence()
    data[section]["stamp_ns"] = data["stamp_ns"] + 1

    with pytest.raises(ContractError):
        validate_transition_input(data)


@pytest.mark.parametrize("section", [
    "vla",
    "safety",
    "navigation",
    "perception",
    "mission",
    "history",
])
def test_stale_evidence(section):
    data = valid_evidence()

    data[section]["stamp_ns"] = (
        data["stamp_ns"] - MAX_EVIDENCE_AGE_NS - 1
    )

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_freshness_boundary():
    data = valid_evidence()

    data["perception"]["stamp_ns"] = (
        data["stamp_ns"] - MAX_EVIDENCE_AGE_NS
    )

    assert validate_transition_input(data) is True


def test_missing_evidence_timestamp():
    data = valid_evidence()
    del data["safety"]["stamp_ns"]

    with pytest.raises(ContractError):
        validate_transition_input(data)


@pytest.mark.parametrize("field", [
    "cancel_confirmed",
    "safe_stop_confirmed",
    "target_id",
    "route_id",
])
def test_missing_navigation_evidence(field):
    data = valid_evidence()
    del data["navigation"][field]

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_invalid_stop_confirmation():
    data = valid_evidence()
    data["navigation"]["safe_stop_confirmed"] = "true"

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_missing_location_evidence():
    data = valid_evidence()
    del data["perception"]["target_location_validated"]

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_valid_report_ack():
    data = valid_evidence()

    data["history"]["reported_targets"] = ["victim_01"]

    data["history"]["report_ack"] = {
        "confirmed": True,
        "target_id": "victim_01",
        "event_id": "report_001",
        "stamp_ns": data["stamp_ns"],
    }

    assert validate_transition_input(data) is True


def test_unrecorded_report_ack():
    data = valid_evidence()

    data["history"]["report_ack"] = {
        "confirmed": True,
        "target_id": "victim_01",
        "event_id": "report_001",
        "stamp_ns": data["stamp_ns"],
    }

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_missing_report_event_id():
    data = valid_evidence()

    data["history"]["reported_targets"] = ["victim_01"]

    data["history"]["report_ack"] = {
        "confirmed": True,
        "target_id": "victim_01",
        "event_id": None,
        "stamp_ns": data["stamp_ns"],
    }

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_duplicate_candidate():
    data = valid_evidence()

    candidate = data["mission"]["candidates"][0]
    data["mission"]["candidates"].append(candidate.copy())

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_future_candidate():
    data = valid_evidence()

    data["mission"]["candidates"][0]["stamp_ns"] = (
        data["stamp_ns"] + 1
    )

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_stale_candidate():
    data = valid_evidence()

    data["mission"]["candidates"][0]["stamp_ns"] = (
        data["stamp_ns"] - MAX_EVIDENCE_AGE_NS - 1
    )

    with pytest.raises(ContractError):
        validate_transition_input(data)


def test_empty_candidates():
    data = valid_evidence()
    data["mission"]["candidates"] = []

    assert validate_transition_input(data) is True


def test_invalid_candidate_list():
    data = valid_evidence()
    data["mission"]["candidates"] = None

    with pytest.raises(ContractError):
        validate_transition_input(data)
