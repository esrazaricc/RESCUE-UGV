"""Bounded observation recovery; no ROS dependency, no safety overrides."""
import math
import numpy as np
from rescue_verify_plan_approach import viewpoints, distance, stage_minimum

def angle(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
def bearing(a,b):return math.atan2(b[1]-a[1],b[0]-a[0])
def resume_reference(r,feed):
    if r.get('status')!='TARGET_TEMPORARILY_LOST' or not r.get('views'):raise ValueError('NOT_RECOVERABLE_LOSS_REPORT')
    v=r['views'][-1]
    if v.get('action_status')!=5 or v.get('odometry_stopped_verified') is not True:raise ValueError('STOP_SESSION_REQUIRED: last action not canceled/stopped')
    pose=v['final_pose']; target=r['initial_map_xy_m']; stamp=int(feed['stamp_ns'])
    if len(pose)!=3 or len(target)!=2 or not np.isfinite(pose+target).all() or stamp<=0:raise ValueError('INVALID_RESUME_DATA')
    if feed['result'].get('stamp_ns')!=stamp:raise ValueError('LOSS_FEED_STAMP_MISMATCH')
    return pose,stamp,target

def rank_views(goals,pose,target):
    # Reduce time facing away from the target. These angles are ranking proxies,
    # not a guarantee of camera visibility along the actual Nav2 path.
    def score(g):
        e=angle(g['travel_yaw'],bearing(pose,target)); turn=angle(pose[2],g['travel_yaw'])
        return (e<=math.radians(30),g['score']-10*e-2*turn)
    return sorted(goals,key=score,reverse=True)

def plan_views(grid,res,origin,rot,pose,target,visited,diag):
    return rank_views(viewpoints(grid,res,origin,rot,pose,target,visited,diagnostic=diag),pose,target)

def valid_feed(f):
    r=f['result']; tr=r['tracking']
    return tr.get('pose_status')=='ok' and tr.get('pose_lookup') in ('exact','interpolated') and all(r['sensor_status'].get(k)=='ok' for k in ('rgb','thermal','depth'))
