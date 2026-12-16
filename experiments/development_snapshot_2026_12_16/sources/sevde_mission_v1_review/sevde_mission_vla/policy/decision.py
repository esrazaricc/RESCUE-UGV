"""Immutable high-level mission decision output.

Produces proposals only. Never authorizes robot motion.
"""

import json

from dataclasses import dataclass, asdict, field

from .contracts import (
    Action,
    MissionState,
    DecisionSource,
    SCHEMA_VERSION,
)


@dataclass(frozen=True, slots=True)
class MissionDecision:
    mission_id: str
    stamp_ns: int
    decision: Action
    decision_source: DecisionSource
    original_vla_action: Action | None
    target_id: str | None
    reason_code: str
    reason_detail: str
    previous_state: MissionState
    next_state: MissionState
    stop_latched: bool

    schema_version: str = field(
        default=SCHEMA_VERSION,
        init=False,
    )

    requires_supervisor_approval: bool = field(
        default=True,
        init=False,
    )

    motion_authorized: bool = field(
        default=False,
        init=False,
    )

    def __post_init__(self):
        if not isinstance(self.mission_id, str) or not self.mission_id.strip():
            raise ValueError("Invalid mission ID")

        if type(self.stamp_ns) is not int or self.stamp_ns <= 0:
            raise ValueError("Invalid timestamp")

        if not isinstance(self.decision, Action):
            raise ValueError("Invalid decision")

        if not isinstance(self.decision_source, DecisionSource):
            raise ValueError("Invalid decision source")

        if self.original_vla_action is not None:
            if not isinstance(self.original_vla_action, Action):
                raise ValueError("Invalid original VLA action")
            if self.original_vla_action.value > 4:
                raise ValueError("Original action is not a VLA action")

        if self.target_id is not None:
            if not isinstance(self.target_id, str) or not self.target_id.strip():
                raise ValueError("Invalid target ID")

        if not isinstance(self.previous_state, MissionState):
            raise ValueError("Invalid previous state")

        if not isinstance(self.next_state, MissionState):
            raise ValueError("Invalid next state")

        if type(self.stop_latched) is not bool:
            raise ValueError("Invalid STOP latch")

        for value in (self.reason_code, self.reason_detail):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing decision reason")

        if self.stop_latched and self.decision != Action.STOP:
            raise ValueError(
                "Only STOP is allowed while STOP latch is active"
            )

        if self.decision == Action.STOP and not self.stop_latched:
            raise ValueError("STOP must activate the latch")

    def to_dict(self):
        result = asdict(self)

        result["decision"] = self.decision.name
        result["decision_id"] = self.decision.value
        result["decision_source"] = self.decision_source.value

        result["original_vla_action"] = (
            self.original_vla_action.name
            if self.original_vla_action is not None
            else None
        )

        result["previous_state"] = self.previous_state.value
        result["next_state"] = self.next_state.value

        return result

    def to_json(self):
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
