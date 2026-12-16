"""Target-epoch history, bounded cross-target transit; no motion authorization."""
import math
from mission_progress_policy import CONTINUE, classify, vec, dxy, angle, route_verified
from mission_rotation_policy import eligible, rotation_state, ROTATION_REPLAN
from mission_history_policy import RADIUS

MAX_SWITCHES=6

def require(ok,why):
    if not ok: raise ValueError(why)

def same(a,b):return vec(a,2) and vec(b,2) and dxy(a,b)<=.50

def epoch_history(state,target,wp):
    require(vec(target,2) and vec(wp,2),'INVALID_TARGET_OR_POSE')
    h=state.get('epoch_visited_world_xy',[])
    require(all(vec(v,2) for v in h),'INVALID_EPOCH_HISTORY')
    return list(h) if same(state.get('epoch_target_world_xy'),target) else []

def selected_state(state,target,wp):
    h=epoch_history(state,target,wp)
    prior=state.get('epoch_target_world_xy')
    count=state.get('target_switches',0)
    require(type(count) is int and 0<=count<=MAX_SWITCHES,'TARGET_SWITCH_BUDGET_INVALID')
    if prior is not None and not same(prior,target):count+=1
    require(count<=MAX_SWITCHES,'TARGET_SWITCH_BUDGET_EXHAUSTED')
    out=dict(state,epoch_target_world_xy=list(target),epoch_visited_world_xy=h or [list(wp)],target_switches=count)
    if not same(prior,target):out['rotation_replans']=0
    return out

def tf_only(r):
    g=r.get('guard',{})
    return (r.get('cancel_reason')=='LOCAL_ROUTE_REPLAN' and r.get('action_status')==5 and r.get('action_error_code')==0 and g.get('causes')==['TF_SHIFT'] and isinstance(g.get('local_shift_m'),(float,int)) and math.isfinite(g['local_shift_m']) and g['local_shift_m']>.15 and isinstance(g.get('deviation_m'),(float,int)) and 0<=g['deviation_m']<=.25 and g.get('remaining_map_verified') is True and g.get('remaining_standoff_verified') is True)

def transit_decision(r,epoch):
    reason=r.get('cancel_reason')
    if reason is not None and not tf_only(r):return 'UNVERIFIED_PROGRESS'
    if classify(r,reason,r.get('final_stop_zone_verified') is True) not in CONTINUE or r.get('action_error_code')!=0:return 'UNVERIFIED_PROGRESS'
    p,e,t=(r.get(k) for k in ('start_world_xy','final_world_xy','target_world_xy'))
    if not all(vec(v,2) for v in [p,e,t,*epoch]):return 'INVALID_HISTORY'
    if epoch and dxy(p,epoch[-1])>.60:return 'HISTORY_DISCONTINUITY'
    if any(dxy(e,v)<RADIUS for v in epoch[:-1]):return 'OLDER_POSITION_REVISIT'
    if dxy(e,p)<RADIUS or (epoch and dxy(e,epoch[-1])<RADIUS):
        if dxy(p,e)<.25 or dxy(p,t)-dxy(e,t)<.15:return 'SHORT_MOVE_WITHOUT_TARGET_GAIN'
        return 'SHORT_FORWARD_PROGRESS'
    return 'NEW_POSITION'

def progress_state(r,state,clock):
    require(type(clock) is int and clock>0,'INVALID_CLOCK')
    p,e,t=(r[k] for k in ('start_world_xy','final_world_xy','target_world_xy'))
    out=selected_state(state,t,p);h=out['epoch_visited_world_xy'];global_h=out.get('visited_world_xy',[])
    require(all(vec(v,2) for v in global_h) and (not global_h or dxy(global_h[-1],p)<=.60),'GLOBAL_HISTORY_DISCONTINUITY')
    require(transit_decision(r,h) in ('NEW_POSITION','SHORT_FORWARD_PROGRESS'),'TRANSIT_PROGRESS_UNVERIFIED')
    require(all(vec(r.get(k),3) for k in ('final_pose','final_odom_pose')),'FINAL_POSE_INVALID')
    return dict(out,anchor_world_xy=t,visited_world_xy=(global_h or [p])+[e],epoch_visited_world_xy=h+[e],deferred_world_xy=r.get('deferred_world_xy',[]),rotation_replans=0,resume_guard={'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock})

def stop_evidence(r):
    d=r.get('final_stop_diagnostic',{});terms=r.get('route_safety',{}).get('terminal_regions',[])
    return (r.get('final_idle_verified') is True and r.get('final_stop_zone_verified') is True and not r.get('error') and not r.get('stop_error') and r.get('arrived_count')==0 and r.get('semantic_confirmed') is False and route_verified(r) and d.get('verified') is True and d.get('map_guard_verified') is True and d.get('obstacle_clearance_lower_m',0)>=1.30 and 0<=r.get('final_path_deviation_m',999)<=.25 and len(terms)==2 and all(t.get('verified') is True and t.get('radius_m')==.25 for t in terms))

def pose_close(a,b):return vec(a,3) and vec(b,3) and dxy(a,b)<=.10 and angle(a[2]-b[2])<=math.radians(5)

def migrate_a5(m,state,meta):
    """Only the observed A5 rotation/TF-only partial transit pattern. Live snapshot still required."""
    rows=m.get('segments',[])
    require(m.get('architecture')=='persistent_runtime_A5' and m.get('status')=='REPEATED_POSITION_STOP' and len(rows)>=2,'NOT_A5_TRANSIT_STOP')
    r=rows[-1];p=rows[-2];t=r.get('target_world_xy');h=state.get('visited_world_xy',[]);g=state.get('resume_guard',{})
    require(r.get('status')=='REPEATED_POSITION_STOP' and r.get('history_decision')=='OLDER_POSITION_REVISIT' and tf_only(r) and stop_evidence(r),'A5_PARTIAL_TRANSIT_UNVERIFIED')
    require(p.get('status')==ROTATION_REPLAN and eligible(p,p.get('cancel_reason'),p.get('final_stop_zone_verified')) and same(p.get('target_world_xy'),t) and same(state.get('anchor_world_xy'),t),'A5_PREVIOUS_ROTATION_UNVERIFIED')
    require(all(vec(v,2) for v in [t,r.get('start_world_xy'),r.get('final_world_xy'),*h]) and len(h)>=2 and dxy(h[-1],r['start_world_xy'])<=.60 and any(dxy(r['final_world_xy'],v)<RADIUS for v in h[:-1]),'A5_HISTORY_MISMATCH')
    require(pose_close(p.get('final_pose'),r.get('start_pose')) and pose_close(p.get('final_odom_pose'),r.get('start_odom_pose')) and pose_close(g.get('pose'),r.get('start_pose')) and pose_close(g.get('odom'),r.get('start_odom_pose')),'A5_POSE_CHAIN_MISMATCH')
    require(state.get('deferred_world_xy')==r.get('deferred_world_xy') and any(vec(v,2) and not same(v,t) for v in r.get('deferred_world_xy',[])),'A5_TARGET_SWITCH_EVIDENCE_MISSING')
    clock=int(meta['receipt_clock_ns']);require(clock>int(g['clock_ns'])>0 and dxy(meta['map_chassis_xyz'],r['start_pose'])<=.10,'A5_SNAPSHOT_CLOCK_OR_POSE')
    require(dxy(r['start_world_xy'],t)-dxy(r['final_world_xy'],t)>=.30,'A5_TARGET_GAIN_UNVERIFIED')
    # Legacy A5 does not store target epochs. All segments before last are verified rotations;
    # initialize this epoch at the latest verified start, retaining global history.
    require(all(x.get('status')==ROTATION_REPLAN and eligible(x,x.get('cancel_reason'),x.get('final_stop_zone_verified')) and same(x.get('target_world_xy'),t) for x in rows[:-1]),'A5_EPOCH_HISTORY_AMBIGUOUS')
    base=dict(state,epoch_target_world_xy=t,epoch_visited_world_xy=[r['start_world_xy']],target_switches=1)
    out=progress_state(r,base,clock);out['migration']='CROSS_TARGET_TRANSIT_REPLAN';return out
