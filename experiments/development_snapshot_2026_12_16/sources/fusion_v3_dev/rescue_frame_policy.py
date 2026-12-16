"""Frame-safe verification policy. No ROS, no control, no threshold relaxation."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

ASSOCIATION_M=.75
REPLAN_M=.40
PREFLIGHT_M=.10

def vec(x,n):
    a=np.asarray(x,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('INVALID_COORDINATE')
    return a

def dxy(a,b):return float(np.linalg.norm(np.asarray(a)[:2]-np.asarray(b)[:2]))

def project(center,translation,quat):
    return Rotation.from_quat(vec(quat,4)).apply(vec(center,3))+vec(translation,3)

def assoc(anchor,center):return dxy(vec(anchor,3),vec(center,3))<=ASSOCIATION_M

def changed(route_target,live_target,limit=REPLAN_M):return dxy(vec(route_target,2),vec(live_target,2))>limit

def resume_data(report,feed,poses):
    # Old exception handler did not persist final stop proof. This is a hint and
    # odom pose for fresh live idle validation, never a certified stop report.
    if report.get('status')!='VERIFY_STOPPED' or report.get('error')!='TARGET_MAP_DRIFT' or report.get('stop_error'):raise ValueError('NOT_SUPPORTED_RESUME')
    stamp=int(feed['stamp_ns'])
    if stamp<=0 or int(feed['result']['stamp_ns'])!=stamp:raise ValueError('INVALID_FEED_STAMP')
    if not poses:raise ValueError('NO_ODOM_REFERENCE')
    p=poses[-1]; xyz=vec(p['xyz'],3); q=vec(p['quat_xyzw'],4); ps=int(p['stamp_ns'])
    if not stamp<=ps<=stamp+2_500_000_000:raise ValueError('ODOM_REFERENCE_STALE')
    old=report['initial_track']['target_id']; tracks=[t for t in feed['result']['targets'] if t['target_id']==old]
    if len(tracks)!=1:raise ValueError('AMBIGUOUS_RESUME_TRACK')
    t=tracks[0]; pos=t['position']['estimated_center']['odom']
    if pos['frame_id']!='rescue_ugv/odom':raise ValueError('INVALID_ODOM_FRAME')
    center=vec(pos['xyz_m'],3); initial=vec(report['initial_track']['position']['estimated_center']['odom']['xyz_m'],3)
    if not assoc(initial,center):raise ValueError('TRACK_ASSOCIATION_CHANGED')
    return dict(stamp_ns=ps,odom_pose=xyz.tolist(),yaw=float(Rotation.from_quat(q).as_euler('xyz')[2]),hint_odom=center.tolist())
