"""Offline Supervisor interface simulator.

No ROS2 connection, navigation execution or motion authorization.
"""

from dataclasses import dataclass

from ..policy.contracts import Action
from ..policy.decision import MissionDecision


@dataclass(slots=True)
class MockSupervisor:
    route_id: str | None = None
    target_id: str | None = None
    navigation_status: str = "IDLE"
    stopped: bool = True
    stop_latched: bool = False

    def observe(self, decision):
        if (
            isinstance(decision, MissionDecision)
            and decision.decision == Action.STOP
        ):
            self.stop_latched = True
            self.navigation_status = "CANCELLED"
            self.stopped = True

        return self.status()

    def plan(self, route_id, target_id):
        if self.stop_latched or not self.stopped:
            raise ValueError("Planning blocked by safety state")

        for value in (route_id, target_id):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Invalid route or target identity")

        self.route_id = route_id
        self.target_id = target_id
        self.navigation_status = "IDLE"

        return self.status()

    def start(self):
        # Real navigation is intentionally unsupported.
        return {
            "accepted": False,
            "simulated": True,
            "motion_authorized": False,
            "reason": "MOCK_NO_EXECUTION",
        }

    def cancel(self):
        self.navigation_status = "CANCELLED"
        self.stopped = True

        return self.status()

    def status(self):
        return {
            "simulated": True,
            "route_id": self.route_id,
            "target_id": self.target_id,
            "status": self.navigation_status,
            "stationary_confirmed": self.stopped,
            "stop_latched": self.stop_latched,
            "motion_authorized": False,
        }

    def verify_arrival(self, target_id):
        return {
            "simulated": True,
            "target_id": target_id,
            "arrival_verified": False,
            "reason": "NO_REAL_ARRIVAL_EVIDENCE",
            "motion_authorized": False,
        }

    def acknowledge_replan(self, decision, new_route_id, stamp_ns):
        if self.stop_latched or not self.stopped:
            raise ValueError("Safety state blocks acknowledgement")

        if not isinstance(decision, MissionDecision):
            raise ValueError("Decision required")

        if decision.decision != Action.REPLAN:
            raise ValueError("REPLAN decision required")

        if decision.stop_latched:
            raise ValueError("STOP latch active")

        if (
            decision.target_id != self.target_id
            or self.route_id is None
            or new_route_id == self.route_id
            or type(stamp_ns) is not int
            or stamp_ns <= decision.stamp_ns
        ):
            raise ValueError("Invalid replacement plan")

        failed_route = self.route_id

        self.plan(new_route_id, decision.target_id)

        return {
            "confirmed": True,
            "target_id": decision.target_id,
            "failed_route_id": failed_route,
            "new_route_id": new_route_id,
            "request_stamp_ns": decision.stamp_ns,
            "ack_stamp_ns": stamp_ns,
        }
