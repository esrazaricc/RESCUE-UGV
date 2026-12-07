"""V4 fail-closed staging policies. No ROS or Gazebo dependencies."""
import math

MAX_REPLANS = 2
MAX_SHIFT_M = .15  # unchanged from V3
MIN_RECOVERY_PROGRESS_M = .15


def disagreement(drift, target_shift):
    return (not all(math.isfinite(v) for v in (drift, target_shift))
            or drift > MAX_SHIFT_M or target_shift > MAX_SHIFT_M)


def known_route(details):
    # Unknown footprint is not traversable merely because the centerline is free.
    return (details.get('known_footprint_verified') is True
            and details.get('unknown_footprint_samples') == 0
            and details.get('checked_points', 0) > 0)


def recoverable(failures, used):
    return failures == ['AERIAL_ODOM_DISAGREEMENT'] and used < MAX_REPLANS


def recovery_progress(old_distance, new_distance, displacement):
    return (all(math.isfinite(v) for v in (old_distance, new_distance, displacement))
            and displacement >= MIN_RECOVERY_PROGRESS_M
            and old_distance - new_distance >= MIN_RECOVERY_PROGRESS_M)
