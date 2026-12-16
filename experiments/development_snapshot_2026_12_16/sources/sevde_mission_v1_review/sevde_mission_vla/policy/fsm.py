"""High-level mission FSM.

Mock decision mechanism.
No ROS2, Nav2 or direct robot motion.
"""

from .contracts import (
    Action,
    MissionState,
    DecisionSource,
    NavigationStatus,
)

from .validation import ContractError
from .evidence import validate_transition_input
from .decision import MissionDecision
from .hold import MissionHold
from ..memory.stop_store import StopStore
from ..memory.recovery import (
    RecoveryMemory,
    RecoveryPhase,
)


class MissionFSM:

    def __init__(self, mission_id, stop_store_path=None):
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError("Invalid mission ID")

        self._mission_id = mission_id
        self._stop_latched = False
        self._stop_store = None
        self._storage_fault = False

        if stop_store_path is not None:
            try:
                self._stop_store = StopStore(stop_store_path)
                self._stop_latched = self._stop_store.is_latched(
                    mission_id
                )
            except Exception:
                self._storage_fault = True
                self._stop_latched = True
        self._last_stamp_ns = 0
        self._recovery = RecoveryMemory()
        self._consumed_report_events = set()
        self._retired_routes = set()
        self._viewpoint_pending = None
        self._next_target_pending = None
        self._recovery_resume_state = None
        self._completed = False

    @property
    def stop_latched(self):
        return self._stop_latched

    @property
    def mission_id(self):
        return self._mission_id

    def _make_decision(
        self,
        stamp_ns,
        action,
        source,
        original_action,
        target_id,
        reason_code,
        reason_detail,
        previous_state,
        next_state,
    ):
        return MissionDecision(
            mission_id=self._mission_id,
            stamp_ns=stamp_ns,
            decision=action,
            decision_source=source,
            original_vla_action=original_action,
            target_id=target_id,
            reason_code=reason_code,
            reason_detail=reason_detail,
            previous_state=previous_state,
            next_state=next_state,
            stop_latched=self._stop_latched,
        )

    def _stop(
        self,
        stamp_ns,
        reason_code,
        reason_detail,
        previous_state=MissionState.IDLE,
        original_action=None,
        target_id=None,
        source=DecisionSource.SAFETY,
    ):
        self._stop_latched = True

        if self._stop_store is not None:
            try:
                self._stop_store.latch(
                    self._mission_id,
                    stamp_ns,
                    reason_code,
                )
            except Exception:
                self._storage_fault = True

        if self._storage_fault:
            reason_code = "STOP_STORAGE_FAILURE"
            reason_detail = (
                "STOP storage unavailable; fail-closed state active"
            )

        return self._make_decision(
            stamp_ns=stamp_ns,
            action=Action.STOP,
            source=source,
            original_action=original_action,
            target_id=target_id,
            reason_code=reason_code,
            reason_detail=reason_detail,
            previous_state=previous_state,
            next_state=MissionState.STOPPED,
        )

    def evaluate(self, data):

        # Invalid input must fail closed.
        try:
            validate_transition_input(data)

        except ContractError as error:
            return self._stop(
                stamp_ns=max(1, self._last_stamp_ns),
                reason_code="INVALID_INPUT",
                reason_detail=str(error),
            )

        stamp = data["stamp_ns"]

        if data["mission_id"] != self._mission_id:
            return self._stop(
                stamp_ns=stamp,
                reason_code="MISSION_ID_MISMATCH",
                reason_detail="Input belongs to another mission",
            )

        if stamp <= self._last_stamp_ns:
            return self._stop(
                stamp_ns=self._last_stamp_ns,
                reason_code="NON_MONOTONIC_TIMESTAMP",
                reason_detail="Repeated or out-of-order input",
            )

        self._last_stamp_ns = stamp

        safety = data["safety"]
        nav = data["navigation"]
        vla = data["vla"]
        mission = data["mission"]

        state = MissionState(mission["phase"])
        target = mission["active_target_id"]

        original = (
            Action[vla["proposed_action"]]
            if vla["proposed_action"] is not None
            else None
        )

        def stop(code, detail, source=DecisionSource.SAFETY):
            return self._stop(
                stamp_ns=stamp,
                reason_code=code,
                reason_detail=detail,
                previous_state=state,
                original_action=original,
                target_id=target,
                source=source,
            )

        # Priority 1: STOP always overrides other decisions.

        if self._stop_store is not None:
            try:
                if self._stop_store.is_latched(self._mission_id):
                    self._stop_latched = True
            except Exception:
                self._storage_fault = True
                self._stop_latched = True

        if self._storage_fault:
            return stop(
                "STOP_STORAGE_FAILURE",
                "Persistent safety state unavailable",
            )

        if self._stop_latched or safety["stop_latched"]:
            return stop(
                "STOP_LATCH_ACTIVE",
                "STOP latch is active",
            )

        if state == MissionState.STOPPED:
            return stop(
                "STOPPED_STATE",
                "Stopped state requires external release",
            )

        if safety["stop_requested"]:
            return stop(
                "EXTERNAL_STOP_REQUEST",
                "External STOP request received",
            )

        if not safety["sensors_healthy"]:
            return stop(
                "UNHEALTHY_SENSORS",
                "Required sensors are unhealthy",
            )

        if not safety["localization_valid"]:
            return stop(
                "INVALID_LOCALIZATION",
                "Robot localization is invalid",
            )

        if (
            original == Action.STOP
            and vla["score_available"]
            and vla["action_valid"]
        ):
            return stop(
                "VLA_STOP_PROPOSAL",
                "Valid VLA STOP proposal",
                DecisionSource.VLA,
            )

        # Conservative mock rule for unresolved obstacles.
        if nav["obstacle_detected"]:
            return stop(
                "UNRESOLVED_OBSTACLE",
                "Obstacle safety has not been resolved",
            )

        if self._completed or state == MissionState.COMPLETED:
            self._completed = True
            return stop(
                "MISSION_ALREADY_COMPLETED",
                "Completed mission cannot restart automatically",
            )

        # Pending target transition must be acknowledged.

        if self._next_target_pending is not None:
            old_target, new_target, request_stamp = (
                self._next_target_pending
            )

            ack = data["history"].get("next_target_ack")

            if ack is None:
                report = data["history"]["report_ack"]

                if (
                    report["confirmed"]
                    and report["event_id"]
                    in self._consumed_report_events
                ):
                    return stop(
                        "REPORT_EVENT_ALREADY_CONSUMED",
                        "Report event already used",
                    )

                if target != old_target:
                    return stop(
                        "NEXT_TARGET_UNCONFIRMED",
                        "Target changed without acknowledgement",
                    )

                return MissionHold(
                    mission_id=self._mission_id,
                    stamp_ns=stamp,
                    target_id=new_target,
                    reason_code="WAITING_NEXT_TARGET_ACK",
                    reason_detail="Waiting for target acceptance",
                    previous_state=state,
                    next_state=MissionState.NEXT_VICTIM_REQUESTED,
                )

            if (
                type(ack) is not dict
                or ack.get("confirmed") is not True
                or ack.get("old_target_id") != old_target
                or ack.get("new_target_id") != new_target
                or type(ack.get("request_stamp_ns")) is not int
                or ack["request_stamp_ns"] != request_stamp
                or type(ack.get("stamp_ns")) is not int
                or not request_stamp < ack["stamp_ns"] <= stamp
                or target != new_target
                or state != MissionState.VERIFYING
                or nav["status"] != "IDLE"
                or nav["route_failed"]
                or not nav["safe_stop_confirmed"]
                or not safety["stationary_confirmed"]
                or old_target not in data["history"]["reported_targets"]
                or new_target in data["history"]["reported_targets"]
                or data["history"]["report_ack"]["confirmed"]
            ):
                return stop(
                    "INVALID_NEXT_TARGET_ACK",
                    "Target transition acknowledgement invalid",
                )

            self._next_target_pending = None

            return MissionHold(
                mission_id=self._mission_id,
                stamp_ns=stamp,
                target_id=new_target,
                reason_code="NEXT_TARGET_CONFIRMED",
                reason_detail="New target accepted; await fresh evidence",
                previous_state=state,
                next_state=MissionState.VERIFYING,
            )

        if data["history"].get("next_target_ack") is not None:
            return stop(
                "INVALID_NEXT_TARGET_ACK",
                "No pending target transition",
            )

        # Priority 2: navigation recovery.

        recovery = self._recovery

        route_failure = (
            nav["route_failed"]
            or nav["status"] in {
                NavigationStatus.FAILED.value,
                NavigationStatus.BLOCKED.value,
            }
        )

        if (
            state == MissionState.WAITING_SAFE_STOP
            and not recovery.pending
            and not route_failure
        ):
            return stop(
                "RECOVERY_CONTEXT_MISSING",
                "No recorded navigation failure",
            )

        if recovery.pending and target != recovery.target_id:
            return stop(
                "RECOVERY_IDENTITY_INVALID",
                "Active recovery target changed",
            )

        if route_failure:

            if (
                target is None
                or nav["target_id"] != target
                or nav["route_id"] is None
            ):
                return stop(
                    "RECOVERY_IDENTITY_INVALID",
                    "Recovery route or target identity is invalid",
                )

            if nav["route_id"] in self._retired_routes:
                return stop(
                    "RETIRED_ROUTE_REPLAY",
                    "Failure refers to a retired route",
                )

            try:
                started = recovery.begin(target, nav["route_id"])
                if started:
                    self._recovery_resume_state = state

            except ValueError as error:
                return stop(
                    "RECOVERY_IDENTITY_INVALID",
                    str(error),
                )

        def recovery_hold(
            code,
            detail,
            next_state=MissionState.WAITING_SAFE_STOP,
        ):
            return MissionHold(
                mission_id=self._mission_id,
                stamp_ns=stamp,
                target_id=target,
                reason_code=code,
                reason_detail=detail,
                previous_state=state,
                next_state=next_state,
            )

        plan_ack = nav.get("plan_ack")

        if plan_ack is not None:

            if type(plan_ack) is not dict:
                return stop(
                    "INVALID_PLAN_ACK",
                    "Plan acknowledgement must be an object",
                )

            if recovery.phase != RecoveryPhase.WAITING_PLAN_ACK:
                return stop(
                    "INVALID_PLAN_ACK",
                    "No pending REPLAN request",
                )

        if recovery.phase == RecoveryPhase.WAITING_PLAN_ACK:

            if plan_ack is None:
                return recovery_hold(
                    "WAITING_PLAN_ACK",
                    "Waiting for confirmed replacement route",
                    MissionState.REPLAN_REQUESTED,
                )

            if (
                route_failure
                or nav["target_id"] != recovery.target_id
                or nav["route_id"] != plan_ack.get("new_route_id")
                or nav["status"] != NavigationStatus.IDLE.value
                or not nav["safe_stop_confirmed"]
                or not safety["stationary_confirmed"]
            ):
                return stop(
                    "INVALID_PLAN_ACK",
                    "Replacement route or safety evidence invalid",
                )

            if plan_ack.get("new_route_id") in self._retired_routes:
                return stop(
                    "RETIRED_ROUTE_REPLAY",
                    "Replacement route has already been retired",
                )

            failed_route = recovery.failed_route_id

            try:
                recovery.confirm_plan(
                    target_id=plan_ack.get("target_id"),
                    failed_route_id=plan_ack.get("failed_route_id"),
                    new_route_id=plan_ack.get("new_route_id"),
                    request_stamp_ns=plan_ack.get("request_stamp_ns"),
                    ack_stamp_ns=plan_ack.get("ack_stamp_ns"),
                    decision_stamp_ns=stamp,
                    confirmed=plan_ack.get("confirmed"),
                )

            except ValueError as error:
                return stop(
                    "INVALID_PLAN_ACK",
                    str(error),
                )

            self._retired_routes.add(failed_route)

            resume = self._recovery_resume_state
            self._recovery_resume_state = None

            if resume not in {
                MissionState.EXPLORING,
                MissionState.VERIFYING,
                MissionState.APPROACHING,
                MissionState.REPORTING,
            }:
                resume = MissionState.VERIFYING

            return recovery_hold(
                "REPLAN_CONFIRMED",
                "Replacement plan confirmed; await fresh mission state",
                resume,
            )

        if recovery.phase == RecoveryPhase.WAITING_SAFE_STOP:

            if (
                nav["target_id"] != recovery.target_id
                or nav["route_id"] != recovery.failed_route_id
            ):
                return stop(
                    "RECOVERY_IDENTITY_INVALID",
                    "Recovery route or target identity changed",
                )

            navigation_inactive = nav["status"] in {
                NavigationStatus.IDLE.value,
                NavigationStatus.CANCELLED.value,
                NavigationStatus.FAILED.value,
                NavigationStatus.BLOCKED.value,
            }

            safe_to_replan = (
                nav["cancel_confirmed"]
                and nav["safe_stop_confirmed"]
                and safety["stationary_confirmed"]
                and navigation_inactive
            )

            if not safe_to_replan:
                return recovery_hold(
                    "WAITING_SAFE_STOP",
                    "Cancellation and safe stop must be confirmed",
                )

            result = self._make_decision(
                stamp_ns=stamp,
                action=Action.REPLAN,
                source=DecisionSource.STATE_MACHINE,
                original_action=original,
                target_id=target,
                reason_code="ROUTE_FAILURE_SAFE_REPLAN",
                reason_detail=(
                    "Route failure and safe stop confirmed; "
                    "new route planning requested"
                ),
                previous_state=state,
                next_state=MissionState.REPLAN_REQUESTED,
            )

            recovery.mark_requested(stamp)

            return result

        # Priority 3: NEXT_VICTIM.
        history = data["history"]
        report = history["report_ack"]

        navigation_inactive = nav["status"] in {
            NavigationStatus.IDLE.value,
            NavigationStatus.SUCCEEDED.value,
            NavigationStatus.CANCELLED.value,
        }

        if report["confirmed"]:

            if (
                state != MissionState.REPORTING
                or history["previous_action"] != "REPORT"
                or history["previous_result"] != "SUCCESS"
            ):
                return stop(
                    "REPORT_CONTEXT_INVALID",
                    "Report acknowledgement conflicts with mission history",
                )

            if (
                target is None
                or report["target_id"] != target
                or target not in history["reported_targets"]
            ):
                return stop(
                    "REPORT_TARGET_MISMATCH",
                    "Report does not match the active mission target",
                )

            event_id = report["event_id"]

            if event_id in self._consumed_report_events:
                return stop(
                    "REPORT_EVENT_ALREADY_CONSUMED",
                    "Report event was already used for target transition",
                )

            eligible_candidates = [
                candidate
                for candidate in mission["candidates"]
                if (
                    candidate["target_id"] != target
                    and candidate["target_id"]
                    not in history["reported_targets"]
                    and candidate["identity_validated"]
                    and candidate["victim_verified"]
                    and candidate["location_validated"]
                )
            ]

            if eligible_candidates:

                if (
                    not navigation_inactive
                    or not safety["stationary_confirmed"]
                    or not nav["safe_stop_confirmed"]
                ):
                    return stop(
                        "NEXT_VICTIM_UNSAFE_TRANSITION",
                        "Safe inactive navigation is required",
                    )

                # Deterministic mock selection.
                selected = min(
                    eligible_candidates,
                    key=lambda candidate: candidate["target_id"],
                )

                result = self._make_decision(
                    stamp_ns=stamp,
                    action=Action.NEXT_VICTIM,
                    source=DecisionSource.STATE_MACHINE,
                    original_action=original,
                    target_id=selected["target_id"],
                    reason_code="REPORT_CONFIRMED_NEXT_TARGET",
                    reason_detail=(
                        "Current target report confirmed; "
                        "next verified candidate selected"
                    ),
                    previous_state=state,
                    next_state=MissionState.NEXT_VICTIM_REQUESTED,
                )

                self._consumed_report_events.add(event_id)
                self._next_target_pending = (
                    target,
                    selected["target_id"],
                    stamp,
                )

                return result

        # Priority 4: CHANGE_VIEWPOINT.
        perception = data["perception"]

        if self._viewpoint_pending is not None:
            pending_target, request_stamp = self._viewpoint_pending

            if target != pending_target:
                return stop(
                    "VIEWPOINT_TARGET_CHANGED",
                    "Pending viewpoint target changed",
                )

            ack = history.get("viewpoint_ack")

            if ack is None:
                return MissionHold(
                    mission_id=self._mission_id,
                    stamp_ns=stamp,
                    target_id=target,
                    reason_code="WAITING_VIEWPOINT_ACK",
                    reason_detail="Waiting for viewpoint result",
                    previous_state=state,
                    next_state=MissionState.VIEWPOINT_CHANGE_REQUESTED,
                )

            if (
                type(ack) is not dict
                or ack.get("confirmed") is not True
                or ack.get("target_id") != pending_target
                or type(ack.get("request_stamp_ns")) is not int
                or ack["request_stamp_ns"] != request_stamp
                or type(ack.get("stamp_ns")) is not int
                or not request_stamp < ack["stamp_ns"] <= stamp
                or not navigation_inactive
                or not safety["stationary_confirmed"]
                or not nav["safe_stop_confirmed"]
                or state != MissionState.VERIFYING
            ):
                return stop(
                    "INVALID_VIEWPOINT_ACK",
                    "Viewpoint acknowledgement is invalid",
                )

            self._viewpoint_pending = None

            return MissionHold(
                mission_id=self._mission_id,
                stamp_ns=stamp,
                target_id=target,
                reason_code="VIEWPOINT_CONFIRMED",
                reason_detail="Viewpoint result confirmed; await new evidence",
                previous_state=state,
                next_state=MissionState.VERIFYING,
            )

        if history.get("viewpoint_ack") is not None:
            return stop(
                "INVALID_VIEWPOINT_ACK",
                "No pending viewpoint request",
            )

        viewpoint_change_needed = (
            state == MissionState.VERIFYING
            and perception["viewpoint_insufficient"]
            and not perception["victim_verified"]
        )

        if viewpoint_change_needed:

            if (
                target is None
                or perception["target_id"] != target
                or not perception["identity_validated"]
                or target in history["reported_targets"]
            ):
                return stop(
                    "VIEWPOINT_TARGET_INVALID",
                    "Viewpoint target identity is invalid",
                )

            if (
                history["previous_action"] == "VERIFY"
                and history["previous_result"]
                == "INSUFFICIENT_EVIDENCE"
                and perception["alternative_viewpoint_available"]
            ):

                if (
                    not navigation_inactive
                    or not safety["stationary_confirmed"]
                    or not nav["safe_stop_confirmed"]
                ):
                    return stop(
                        "VIEWPOINT_UNSAFE_TRANSITION",
                        "Safe inactive navigation is required",
                    )

                self._viewpoint_pending = (target, stamp)

                return self._make_decision(
                    stamp_ns=stamp,
                    action=Action.CHANGE_VIEWPOINT,
                    source=DecisionSource.STATE_MACHINE,
                    original_action=original,
                    target_id=target,
                    reason_code="INSUFFICIENT_VIEWPOINT_EVIDENCE",
                    reason_detail=(
                        "Current viewpoint is insufficient; "
                        "alternative observation viewpoint requested"
                    ),
                    previous_state=state,
                    next_state=(
                        MissionState.VIEWPOINT_CHANGE_REQUESTED
                    ),
                )

        # Priority 5: validated VLA proposals.

        if (
            original is None
            or not vla["score_available"]
            or not vla["action_valid"]
        ):
            return stop(
                "VLA_PROPOSAL_UNAVAILABLE",
                "No valid VLA action is available",
            )

        if report["confirmed"]:
            return stop(
                "NO_ELIGIBLE_NEXT_TARGET",
                "Report confirmed but no eligible next target",
            )

        if state in {
            MissionState.VIEWPOINT_CHANGE_REQUESTED,
            MissionState.REPLAN_REQUESTED,
            MissionState.NEXT_VICTIM_REQUESTED,
        }:
            return stop(
                "PENDING_TRANSITION_UNCONFIRMED",
                "Previous mission transition is not confirmed",
            )

        if (
            not navigation_inactive
            or not safety["stationary_confirmed"]
            or not nav["safe_stop_confirmed"]
        ):
            return stop(
                "VLA_UNSAFE_TRANSITION",
                "Safe inactive navigation is required",
            )

        if original == Action.EXPLORE:

            if (
                target is not None
                and target not in history["reported_targets"]
            ):
                return stop(
                    "UNFINISHED_ACTIVE_TARGET",
                    "Exploration cannot abandon an unfinished target",
                )

            if vla["target_id"] is not None:
                return stop(
                    "EXPLORE_TARGET_CONFLICT",
                    "Exploration must not contain a victim target",
                )

            if state not in {
                MissionState.IDLE,
                MissionState.EXPLORING,
            }:
                return stop(
                    "EXPLORE_STATE_INVALID",
                    "Exploration is invalid in the current phase",
                )

            next_state = MissionState.EXPLORING
            selected_target = None

        elif original in {
            Action.VERIFY,
            Action.APPROACH,
            Action.REPORT,
        }:

            selected_target = vla["target_id"]

            if (
                selected_target is None
                or perception["target_id"] != selected_target
                or not perception["identity_validated"]
                or selected_target in history["reported_targets"]
                or (
                    target is not None
                    and selected_target != target
                )
            ):
                return stop(
                    "VLA_TARGET_INVALID",
                    "VLA target identity is invalid or inconsistent",
                )

            if original == Action.VERIFY:

                if state not in {
                    MissionState.IDLE,
                    MissionState.EXPLORING,
                    MissionState.VERIFYING,
                }:
                    return stop(
                        "VERIFY_STATE_INVALID",
                        "Verification is invalid in the current phase",
                    )

                next_state = MissionState.VERIFYING

            elif original == Action.APPROACH:

                if (
                    target != selected_target
                    or not perception["victim_verified"]
                    or not perception["target_location_validated"]
                    or perception["viewpoint_insufficient"]
                ):
                    return stop(
                        "APPROACH_EVIDENCE_INSUFFICIENT",
                        "Approach requires a verified active target",
                    )

                if state not in {
                    MissionState.VERIFYING,
                    MissionState.APPROACHING,
                }:
                    return stop(
                        "APPROACH_STATE_INVALID",
                        "Approach is invalid in the current phase",
                    )

                next_state = MissionState.APPROACHING

            else:

                if (
                    target != selected_target
                    or not perception["victim_verified"]
                    or not perception["target_location_validated"]
                    or perception["viewpoint_insufficient"]
                    or not nav["arrival_verified"]
                    or nav["target_id"] != selected_target
                    or nav["route_id"] is None
                    or nav["status"]
                    != NavigationStatus.SUCCEEDED.value
                ):
                    return stop(
                        "REPORT_EVIDENCE_INSUFFICIENT",
                        "Report requires verified target and arrival",
                    )

                if state not in {
                    MissionState.APPROACHING,
                    MissionState.REPORTING,
                }:
                    return stop(
                        "REPORT_STATE_INVALID",
                        "Reporting is invalid in the current phase",
                    )

                next_state = MissionState.REPORTING

        else:
            return stop(
                "UNSUPPORTED_VLA_ACTION",
                "Unsupported VLA proposal",
            )

        return self._make_decision(
            stamp_ns=stamp,
            action=original,
            source=DecisionSource.VLA,
            original_action=original,
            target_id=selected_target,
            reason_code="VLA_PROPOSAL_ACCEPTED",
            reason_detail=(
                "VLA proposal satisfies current mock mission guards"
            ),
            previous_state=state,
            next_state=next_state,
        )
