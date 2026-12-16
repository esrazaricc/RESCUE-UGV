"""Pure mission outcome policy. Staging progress is not victim arrival."""
import math

CONTINUE = {'PREFIX_REACHED','PREFIX_REPLAN_AFTER_MOTION','NAV_SUCCEEDED_REPLAN_REQUIRED'}

def dxy(a,b): return math.dist(a[:2], b[:2])
def angle(a): return abs(math.atan2(math.sin(a), math.cos(a)))
def vec(v,n): return isinstance(v,(tuple,list)) and len(v)==n and all(isinstance(x,(int,float)) and math.isfinite(x) for x in v)

def route_verified(r):
    s=r.get('route_safety',{}); g=r.get('goal',{})
    return (s.get('known_footprint_verified') is True and s.get('escape_used') is False
            and 1 <= s.get('minimum_clearance_m',0) and 0 < s.get('route_length_m',999) <= 6
            and g.get('strict_known_route') is True)

def classify(r, reason, final_location_safe):
    """Do not relax route clearance, final stop or arrival checks. Replan from new pose."""
    if r.get('final_idle_verified') is not True or r.get('error') or r.get('stop_error'):
        return 'STOP_SESSION_REQUIRED'
    if not route_verified(r): return 'ROUTE_EVIDENCE_UNVERIFIED'
    if not final_location_safe: return 'FINAL_STOP_ZONE_UNVERIFIED'
    p=r['final_pose']; g=r['goal']; op=r['final_odom_pose']; start=r['start_odom_pose']
    if not all(vec(v,3) for v in (p,op,start)): return 'POSE_UNVERIFIED'
    if not .30<=dxy(op,start)<=6.5 or not .30<=r.get('odometry_travel_m',0)<=6.5:
        return 'NO_PHYSICAL_PROGRESS'
    if reason=='LOCAL_ROUTE_REPLAN' and r.get('action_status') in (4,5):
        return 'PREFIX_REPLAN_AFTER_MOTION'
    if reason is not None: return reason
    if r.get('action_status')!=4 or r.get('action_error_code')!=0: return 'PREFIX_NOT_REACHED'
    if dxy(p,[g['x'],g['y']])<=.15 and angle(p[2]-g['yaw'])<=.25:
        return 'PREFIX_REACHED'
    return 'NAV_SUCCEEDED_REPLAN_REQUIRED'

def resume_success_with_residual(mission,state,clock_ns):
    """Migration from the old runner's false mission failure, never from an unresolved stop."""
    def req(x,msg):
        if not x: raise ValueError(msg)
    rows=mission.get('segments',[]);req(len(rows)>=2,'MIGRATION_REQUIRES_HISTORY')
    r=rows[-1];prev=rows[-2];g=r.get('goal',{})
    req(mission.get('status')==r.get('status')=='PREFIX_NOT_REACHED' and r.get('action_status')==4 and r.get('action_error_code')==0 and r.get('final_idle_verified') is True and not r.get('error') and not r.get('stop_error'),'MIGRATION_NOT_VERIFIED_SUCCESS')
    req(prev.get('status') in CONTINUE and prev.get('final_idle_verified') is True and prev.get('action_status')==4 and prev.get('action_error_code')==0,'MIGRATION_PREVIOUS_NOT_SAFE')
    req(route_verified(r) and r.get('arrived_count')==0 and r.get('semantic_confirmed') is False,'MIGRATION_ROUTE_UNVERIFIED')
    p=r['final_pose'];o=r['final_odom_pose'];start=prev['final_odom_pose'];w=r['final_world_xy'];a=state['anchor_world_xy'];h=state['visited_world_xy']
    req(all(vec(v,n) for v,n in [(p,3),(o,3),(start,3),(prev['final_pose'],3),(r['start_pose'],3),(w,2),(a,2),(r['target_world_xy'],2),(r['start_world_xy'],2)]),'MIGRATION_POSE_INVALID')
    req(h and all(vec(v,2) for v in h) and dxy(h[-1],prev['final_world_xy'])<=1e-6 and dxy(h[-1],r['start_world_xy'])<=.60 and dxy(a,r['target_world_xy'])<=1e-6 and dxy(r['start_pose'],prev['final_pose'])<=.10,'MIGRATION_HISTORY_MISMATCH')
    req(.30<=dxy(o,start)<=6.5 and .30<=r.get('odometry_travel_m',0)<=6.5 and dxy(p,[g['x'],g['y']])<=.25 and angle(p[2]-g['yaw'])<=.25 and all(dxy(w,v)>=.45 for v in h) and clock_ns>0,'MIGRATION_RESIDUAL_OR_PROGRESS_REJECTED')
    return {'anchor_world_xy':a,'visited_world_xy':h+[w],'resume_guard':{'pose':p,'odom':o,'clock_ns':clock_ns},'migration':'NAV_SUCCEEDED_REPLAN_REQUIRED'}
