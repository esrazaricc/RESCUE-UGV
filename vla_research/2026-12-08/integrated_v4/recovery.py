"""Bounded recovery after verified cancellation; never authorize motion itself."""
import math

class MapRefreshRequired(RuntimeError):
    pass

def recoverable(error, stationary, interrupted, count, limit=3):
    return (type(error) is RuntimeError and str(error).startswith('STALE global ') and stationary is True and not interrupted and count < limit)

def motion_audit(initial_world, initial_odom, final_odom, final_world):
    if any(len(p)!=3 or not all(math.isfinite(x) for x in p) for p in (initial_world, initial_odom, final_odom, final_world)):
        raise ValueError('invalid pose')
    wrap=lambda x:math.atan2(math.sin(x),math.cos(x))
    a=initial_world[2]-initial_odom[2];dx=final_odom[0]-initial_odom[0];dy=final_odom[1]-initial_odom[1]
    predicted=[initial_world[0]+math.cos(a)*dx-math.sin(a)*dy,initial_world[1]+math.sin(a)*dx+math.cos(a)*dy,wrap(initial_world[2]+final_odom[2]-initial_odom[2])]
    return {'estimated_world_from_odom':predicted,'gazebo_final_world':final_world,'position_difference_m':math.dist(predicted[:2],final_world[:2]),'yaw_difference_deg':abs(math.degrees(wrap(predicted[2]-final_world[2]))),'physical_displacement_m':math.dist(initial_world[:2],final_world[:2]),'physical_yaw_change_deg':math.degrees(wrap(final_world[2]-initial_world[2])),'reference':'SDF initial pose, initial and final measured odometry, post-run Gazebo pose; not synchronized; evaluation only'}
