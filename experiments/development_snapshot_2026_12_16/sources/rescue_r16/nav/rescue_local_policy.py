"""Separate long-range target projection from local-route TF displacement.
No ROS, no motion authorization. All lengths in metres.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import rescue_frame_policy as fp

LOCAL_SHIFT_LIMIT=.15
TARGET_ODOM_SHIFT_LIMIT=.40

def local_shift(points, old_tf, new_tf):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():raise ValueError('INVALID_LOCAL_PATH')
    xyz=np.column_stack((p,np.zeros(len(p))))
    a=Rotation.from_quat(fp.vec(old_tf['quat'],4)); b=Rotation.from_quat(fp.vec(new_tf['quat'],4))
    od=a.inv().apply(xyz-fp.vec(old_tf['translation'],3))
    current=b.apply(od)+fp.vec(new_tf['translation'],3)
    return float(np.linalg.norm((current-xyz)[:,:2],axis=1).max())

def reason(points, old_tf, new_tf, odom_at_plan, odom_now, limit=LOCAL_SHIFT_LIMIT):
    if not 0<limit<=LOCAL_SHIFT_LIMIT:raise ValueError('INVALID_LOCAL_SHIFT_LIMIT')
    s=local_shift(points,old_tf,new_tf)
    d=fp.dxy(fp.vec(odom_at_plan,3),fp.vec(odom_now,3))
    return ('LOCAL_ROUTE_FRAME_SHIFT' if s>limit else 'TARGET_ODOM_SHIFT' if d>TARGET_ODOM_SHIFT_LIMIT else None),s,d

def resume_stable(report,feed,poses):
    if report.get('status')!='INDEPENDENT_OBSERVATIONS_INSUFFICIENT' or report.get('final_idle_verified') is not True:raise ValueError('PREVIOUS_IDLE_NOT_VERIFIED')
    if not report.get('views') or report.get('stop_error'):raise ValueError('PREVIOUS_STOP_UNCERTAIN')
    if any(v.get('odometry_stopped_verified') is not True or v.get('action_status') not in (4,5,6) for v in report['views']):raise ValueError('UNRESOLVED_VIEW')
    if not poses:raise ValueError('NO_ODOM_REFERENCE')
    p=poses[-1]; stamp=int(p['stamp_ns']);fs=int(feed['stamp_ns'])
    if not 0<fs<=stamp<=fs+2_500_000_000 or int(feed['result']['stamp_ns'])!=fs:raise ValueError('STALE_REFERENCE')
    initial=report['initial_track']; center=fp.vec(initial['position']['estimated_center']['odom']['xyz_m'],3)
    if initial['position']['estimated_center']['odom']['frame_id']!='rescue_ugv/odom':raise ValueError('ODOM_FRAME')
    tracks=[t for t in feed['result']['targets'] if t['target_id']==initial['target_id']]
    if len(tracks)>1:raise ValueError('AMBIGUOUS_TRACK')
    if tracks:
        pos=tracks[0]['position']['estimated_center']['odom']; c=fp.vec(pos['xyz_m'],3)
        if pos['frame_id']!='rescue_ugv/odom' or not fp.assoc(center,c):raise ValueError('AMBIGUOUS_TRACK')
        center=c
    elif report['views'][-1].get('projection_at_replan'):
        c=fp.vec(report['views'][-1]['projection_at_replan']['odom_xyz_m'],3)
        if not fp.assoc(center,c):raise ValueError('AMBIGUOUS_HINT')
        center=c
    return dict(stamp_ns=stamp,odom_pose=fp.vec(p['xyz'],3).tolist(),yaw=float(Rotation.from_quat(fp.vec(p['quat_xyzw'],4)).as_euler('xyz')[2]),hint_odom=center.tolist())

def remaining_route(points, pose):
    p=np.asarray(points,float); q=fp.vec(np.asarray(pose)[:2],2)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():raise ValueError('INVALID_PATH')
    a=p[:-1]; b=p[1:]; d=b-a
    u=np.clip(np.sum((q-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
    proj=a+u[:,None]*d; i=int(np.argmin(np.linalg.norm(proj-q,axis=1)))
    return np.vstack((q,proj[i],p[i+1:]))

class MapGuard:
    """Conservative independent SLAM-grid check, not the Nav2 controller's actual path."""
    def __init__(self, grid,res,origin,yaw):
        from scipy.ndimage import distance_transform_edt
        g=np.asarray(grid);self.res=float(res);self.origin=fp.vec(origin,2)
        if g.ndim!=2 or not g.size or not np.isfinite(g).all() or not 0<res<=.25:raise ValueError('INVALID_MAP')
        self.g=g;self.rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        self.known=distance_transform_edt(np.pad(g==0,1,constant_values=False))[1:-1,1:-1]*res
        self.obs=distance_transform_edt(np.pad(g<=0,1,constant_values=False))[1:-1,1:-1]*res
    def check(self, path):
        p=np.asarray(path,float); samples=[]
        for a,b in zip(p[:-1],p[1:]):
            samples.extend(a+(b-a)*t for t in np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/(self.res/2)))+1)))
        if not samples:return False
        f=(np.asarray(samples)-self.origin)@self.rot/self.res; ij=np.floor(f).astype(int);x,y=ij.T
        if not np.all((x>=0)&(y>=0)&(x<self.g.shape[1])&(y<self.g.shape[0])):return False
        # Centre-to-centre distance less conservative square support and sampling offset.
        margin=(np.linalg.norm(f-ij-.5,axis=1)+np.sqrt(.5))*self.res
        known=self.known[y,x]-margin;obs=self.obs[y,x]-margin
        return bool(np.all(self.g[y,x]==0) and np.all(known>=np.hypot(.58,.57)+self.res/4) and np.all(obs>=1.) and obs[-1]>=1.3)
