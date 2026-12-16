"""Non-action output for navigation recovery waiting.

A hold is not a ninth action class.
It cannot authorize motion or clear a STOP latch.
"""

import json

from dataclasses import dataclass, field

from .contracts import (
    MissionState,
    SCHEMA_VERSION,
)


@dataclass(frozen=True, slots=True)
class MissionHold:
    mission_id: str
    stamp_ns: int
    target_id: str | None
    reason_code: str
    reason_detail: str
    previous_state: MissionState

    schema_version: str = field(
        default=SCHEMA_VERSION,
        init=False,
    )

    next_state: MissionState = MissionState.WAITING_SAFE_STOP

    motion_authorized: bool = field(
        default=False,
        init=False,
    )

    requires_supervisor_approval: bool = field(
        default=True,
        init=False,
    )

    def __post_init__(self):
        if not isinstance(self.mission_id, str) or not self.mission_id.strip():
            raise ValueError("Invalid mission ID")

        if type(self.stamp_ns) is not int or self.stamp_ns <= 0:
            raise ValueError("Invalid timestamp")

        if not isinstance(self.previous_state, MissionState):
            raise ValueError("Invalid previous state")

        if not isinstance(self.next_state, MissionState):
            raise ValueError("Invalid next state")

        if self.next_state in {
            MissionState.STOPPED,
            MissionState.COMPLETED,
        }:
            raise ValueError("Invalid hold transition")

        if self.previous_state == MissionState.STOPPED:
            raise ValueError("Hold cannot replace latched STOP")

        if self.target_id is not None:
            if not isinstance(self.target_id, str) or not self.target_id.strip():
                raise ValueError("Invalid target ID")

        for value in (self.reason_code, self.reason_detail):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing hold reason")

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "mission_id": self.mission_id,
            "stamp_ns": self.stamp_ns,
            "output_type": "HOLD",
            "decision": None,
            "decision_id": None,
            "decision_source": "STATE_MACHINE",
            "target_id": self.target_id,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "previous_state": self.previous_state.value,
            "next_state": self.next_state.value,
            "requires_supervisor_approval": True,
            "motion_authorized": False,
            "requires_safe_stop_confirmation": True,
        }

    def to_json(self):
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
