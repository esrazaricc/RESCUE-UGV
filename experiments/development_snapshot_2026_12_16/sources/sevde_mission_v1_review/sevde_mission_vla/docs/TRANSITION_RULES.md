# High-Level Mission FSM - Transition Rules

Status: Mock interface design
Schema version: 1.0
Reference main commit: fe8247a

## 1. Scope

The FSM consumes five existing Masked V2 action proposals
and supports eight high-level mission decisions.

No model architecture modification.
No model training or ONNX export.
No ROS2, Nav2 or cmd_vel publication.
No direct motion authorization.

## 2. Decision priority

1. STOP
2. REPLAN
3. NEXT_VICTIM
4. CHANGE_VIEWPOINT
5. Valid and context-compatible VLA proposal

Invalid, missing, stale or contradictory required evidence
must not produce a movement-related proposal.

## 3. STOP

Conditions:
- Existing STOP latch
- Explicit STOP request
- Valid VLA STOP proposal
- Unhealthy required sensors
- Invalid localization
- Unsafe or invalid required evidence

Effects:
- Activate persistent STOP latch.
- Block all other decisions.
- Never release the latch automatically.
- Never authorize motion.

## 4. REPLAN

Conditions:
- No active STOP latch.
- Route failure or navigation blockage.
- Relevant route and target identity available.
- Navigation cancellation confirmed.
- Safe stop confirmed.
- Robot stationary confirmed.
- No unresolved immediate safety hazard.

Effects:
- Request a new route plan.
- Preserve the current mission target.
- Do not start navigation.

If safe stop is not confirmed, block movement-related
proposals and wait for external safety confirmation.

A navigation recovery hold is not an automatic release
of a safety STOP latch.

## 5. NEXT_VICTIM

Conditions:
- No active STOP latch.
- Current mission target is known.
- Current target report is acknowledged.
- Report acknowledgement matches the current target.
- Current target exists in reported target history.
- A different verified candidate exists.
- Candidate identity and location are validated.
- Candidate has not already been reported.
- Navigation is inactive and robot is stationary.

Effects:
- Propose the next target.
- Do not mark the proposed target as completed.
- Do not start navigation.
- Prevent duplicate report event consumption.

## 6. CHANGE_VIEWPOINT

Conditions:
- No active STOP latch.
- Current mission is in verification phase.
- Target identity matches the active mission target.
- Current viewpoint evidence is insufficient.
- Victim verification is not complete.
- An alternative viewpoint is available.
- Navigation is inactive and robot is stationary.

Effects:
- Request an alternative observation viewpoint.
- Preserve the current target identity.
- Do not authorize motion.

## 7. Existing VLA actions

EXPLORE:
- Valid VLA proposal.
- No unresolved safety or navigation failure.
- No unfinished target task that would be abandoned.

VERIFY:
- Valid target identity.
- Target matches the active task, if one exists.

APPROACH:
- Verified victim.
- Validated target identity and location.
- Target identity matches the active mission target.

REPORT:
- Verified victim.
- Validated target identity.
- Verified navigation arrival for the same target.
- Target has not already been reported.

A REPORT proposal alone is not mission completion.

## 8. Evidence handling

- Reject future evidence.
- Reject stale required live evidence.
- Reject inconsistent target identities.
- Reject duplicate candidate identities.
- Reject repeated decision timestamps.
- Track consumed report event IDs.
- Never infer persistent target identity from a model slot.

The current two-second freshness threshold is provisional.
Persistent report records require separate lifetime rules.

## 9. Output invariants

motion_authorized = false
requires_supervisor_approval = true

The next state in a decision is a proposed transition,
not proof of successful execution.

## 10. Integration limitations

The real ONNX contract and Supervisor API are pending.

STOP latch reset authority is not yet defined.
Automatic reset is prohibited.

Navigation recovery hold representation requires a
separate output contract from latched safety STOP.

Candidate selection will be deterministic in mock tests.
Operational target prioritization is not yet defined.
