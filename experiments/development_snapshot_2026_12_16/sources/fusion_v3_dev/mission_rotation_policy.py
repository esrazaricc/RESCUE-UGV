"""Bounded rotation-only replan. Never counts as translation or victim arrival."""
import math
from mission_progress_policy import vec,dxy,angle,route_verified
from mission_target_policy import deferred_after_attempt
ROTATION_REPLAN='TF_SHIFT_ROTATION_REPLAN'
MAX_ROTATION_REPLANS=6

def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)

def eligible(r, reason, safe, legacy=False):
    if reason!='LOCAL_ROUTE_REPLAN' or not safe or r.get('final_idle_verified') is not True or r.get('error') or r.get('stop_error'):return False
    if r.get('action_status')!=5 or r.get('action_error_code')!=0 or r.get('arrived_count')!=0 or r.get('semantic_confirmed') is not False or not route_verified(r):return False
    guard=r.get('guard',{});shift=guard.get('local_shift_m');dev=guard.get('deviation_m')
    if not finite(shift) or shift<=.15 or not finite(dev) or not 0<=dev<=.25:return False
    if not legacy and (guard.get('causes')!=['TF_SHIFT'] or guard.get('remaining_map_verified') is not True or guard.get('remaining_standoff_verified') is not True):return False
    p,o=r.get('start_odom_pose'),r.get('final_odom_pose');travel=r.get('odometry_travel_m');final=r.get('final_stop_diagnostic',{});terms=r['route_safety'].get('terminal_regions',[])
    if not vec(p,3) or not vec(o,3) or not finite(travel) or not 0<=travel<=.10 or dxy(p,o)>.10 or angle(o[2]-p[2])<math.radians(10):return False
    if r.get('final_stop_zone_verified') is not True or final.get('verified') is not True or final.get('map_guard_verified') is not True or final.get('obstacle_clearance_lower_m',0)<1.3 or not 0<=r.get('final_path_deviation_m',999)<=.25:return False
    if len(terms)!=2 or not all(t.get('verified') is True and t.get('radius_m')==.25 for t in terms):return False
    return True

def rotation_state(r,state,clock,count):
    if not 1<=count<=MAX_ROTATION_REPLANS or not isinstance(clock,int) or clock<=0:raise ValueError('ROTATION_REPLAN_BUDGET_OR_CLOCK')
    a=r.get('target_world_xy');h=state.get('visited_world_xy',[]);w=r.get('start_world_xy');e=r.get('final_world_xy')
    if not all(vec(v,2) for v in [a,w,e]+h) or not all(vec(r.get(k),3) for k in ('final_pose','final_odom_pose','start_pose','start_odom_pose')):raise ValueError('ROTATION_POSE_UNVERIFIED')
    if h and (dxy(h[-1],w)>.60 or dxy(h[-1],e)>.60):raise ValueError('ROTATION_HISTORY_DISCONTINUITY')
    if dxy(w,e)>.25:raise ValueError('ROTATION_WORLD_DISCONTINUITY')
    deferred=r.get('deferred_world_xy',[])
    if not all(vec(v,2) for v in deferred):raise ValueError('ROTATION_DEFERRED_INVALID')
    return {'anchor_world_xy':a,'visited_world_xy':h or [w],'deferred_world_xy':deferred,'rotation_replans':count,'resume_guard':{'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock}}

def migrate_a4(m,state,meta):
    rows=m.get('segments',[])
    if m.get('architecture')!='persistent_runtime_A4' or m.get('status')!='NO_PHYSICAL_PROGRESS' or not rows:raise ValueError('NOT_A4_ROTATION_FAILURE')
    r=rows[-1]
    if r.get('status')!='NO_PHYSICAL_PROGRESS' or not eligible(r,'LOCAL_ROUTE_REPLAN',r.get('final_stop_zone_verified'),legacy=True):raise ValueError('A4_ROTATION_NOT_VERIFIED')
    g=state.get('resume_guard',{});clock=int(meta['receipt_clock_ns'])
    if not clock>int(g['clock_ns'])>0 or dxy(meta['map_chassis_xyz'],r['start_pose'])>.10:raise ValueError('A4_SNAPSHOT_MISMATCH')
    for k,src in [('pose','start_pose'),('odom','start_odom_pose')]:
        if not vec(g.get(k),3) or dxy(g[k],r[src])>.10 or angle(g[k][2]-r[src][2])>math.radians(5):raise ValueError('A4_PRIOR_POSE_MISMATCH')
    if not vec(state.get('anchor_world_xy'),2) or not any(dxy(state['anchor_world_xy'],v)<=.50 for v in r.get('deferred_world_xy',[])+[r['target_world_xy']]):raise ValueError('A4_TARGET_CONTINUITY')
    out=rotation_state(r,state,clock,1);out['migration']=ROTATION_REPLAN;return out
