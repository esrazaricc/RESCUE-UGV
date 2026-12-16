"""High-level mission decision contract.

No ROS, Nav2, motor commands or model training.
"""

from enum import Enum, IntEnum

SCHEMA_VERSION = "1.0"


class Action(IntEnum):
    EXPLORE = 0
    VERIFY = 1
    APPROACH = 2
    REPORT = 3
    STOP = 4
    CHANGE_VIEWPOINT = 5
    REPLAN = 6
    NEXT_VICTIM = 7


VLA_ACTIONS = frozenset({
    Action.EXPLORE,
    Action.VERIFY,
    Action.APPROACH,
    Action.REPORT,
    Action.STOP,
})

FSM_ACTIONS = frozenset({
    Action.CHANGE_VIEWPOINT,
    Action.REPLAN,
    Action.NEXT_VICTIM,
})


class MissionState(str, Enum):
    IDLE = "IDLE"
    EXPLORING = "EXPLORING"
    VERIFYING = "VERIFYING"
    APPROACHING = "APPROACHING"
    REPORTING = "REPORTING"
    VIEWPOINT_CHANGE_REQUESTED = "VIEWPOINT_CHANGE_REQUESTED"
    WAITING_SAFE_STOP = "WAITING_SAFE_STOP"
    REPLAN_REQUESTED = "REPLAN_REQUESTED"
    NEXT_VICTIM_REQUESTED = "NEXT_VICTIM_REQUESTED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


class DecisionSource(str, Enum):
    VLA = "VLA"
    STATE_MACHINE = "STATE_MACHINE"
    SAFETY = "SAFETY"


class NavigationStatus(str, Enum):
    UNKNOWN = "UNKNOWN"
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    BLOCKED = "BLOCKED"


class ActionResult(str, Enum):
    UNKNOWN = "UNKNOWN"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    CANCELLED = "CANCELLED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NO_MOTION = "NO_MOTION"
