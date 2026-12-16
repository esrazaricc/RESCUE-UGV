"""Navigation recovery memory for mock mission decisions.

No navigation execution or motion authorization.
"""

from dataclasses import dataclass
from enum import Enum


class RecoveryPhase(str, Enum):
    IDLE = "IDLE"
    WAITING_SAFE_STOP = "WAITING_SAFE_STOP"
    WAITING_PLAN_ACK = "WAITING_PLAN_ACK"


@dataclass(slots=True)
class RecoveryMemory:

    phase: RecoveryPhase = RecoveryPhase.IDLE
    target_id: str | None = None
    failed_route_id: str | None = None
    request_stamp_ns: int | None = None
    last_completed_route_id: str | None = None

    @property
    def pending(self):
        return self.phase != RecoveryPhase.IDLE

    def begin(self, target_id, route_id):

        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("Invalid recovery target")

        if not isinstance(route_id, str) or not route_id.strip():
            raise ValueError("Invalid failed route")

        if self.pending:
            if (
                self.target_id != target_id
                or self.failed_route_id != route_id
            ):
                raise ValueError("Recovery identity conflict")

            return False

        self.target_id = target_id
        self.failed_route_id = route_id
        self.request_stamp_ns = None
        self.phase = RecoveryPhase.WAITING_SAFE_STOP

        return True

    def mark_requested(self, stamp_ns):

        if self.phase != RecoveryPhase.WAITING_SAFE_STOP:
            raise ValueError("REPLAN request already issued or invalid")

        if type(stamp_ns) is not int or stamp_ns <= 0:
            raise ValueError("Invalid request timestamp")

        self.request_stamp_ns = stamp_ns
        self.phase = RecoveryPhase.WAITING_PLAN_ACK

    def confirm_plan(
        self,
        target_id,
        failed_route_id,
        new_route_id,
        request_stamp_ns,
        ack_stamp_ns,
        decision_stamp_ns,
        confirmed,
    ):

        if self.phase != RecoveryPhase.WAITING_PLAN_ACK:
            raise ValueError("No pending REPLAN request")

        if confirmed is not True:
            raise ValueError("Plan acknowledgement not confirmed")

        if target_id != self.target_id:
            raise ValueError("Recovery target mismatch")

        if failed_route_id != self.failed_route_id:
            raise ValueError("Failed route mismatch")

        if (
            not isinstance(new_route_id, str)
            or not new_route_id.strip()
            or new_route_id == self.failed_route_id
        ):
            raise ValueError("Invalid replacement route")

        if (
            type(request_stamp_ns) is not int
            or request_stamp_ns != self.request_stamp_ns
        ):
            raise ValueError("Request timestamp mismatch")

        if (
            type(ack_stamp_ns) is not int
            or type(decision_stamp_ns) is not int
            or ack_stamp_ns <= self.request_stamp_ns
            or ack_stamp_ns > decision_stamp_ns
        ):
            raise ValueError("Invalid acknowledgement timestamp")

        self.last_completed_route_id = new_route_id

        self.phase = RecoveryPhase.IDLE
        self.target_id = None
        self.failed_route_id = None
        self.request_stamp_ns = None

        return True
