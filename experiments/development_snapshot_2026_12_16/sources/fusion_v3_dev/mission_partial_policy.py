"""TF-only short transit checkpoint; no success/arrival credit."""
import math
from mission_progress_policy import vec,dxy,angle
from mission_transit_policy import tf_only,stop_evidence,pose_close,same,require,selected_state
from mission_rotation_policy import MAX_ROTATION_REPLANS
PARTIAL='TF_SHIFT_SHORT_TRANSIT_REPLAN'

def partial_ok(r):
    if not tf_only(r) or not stop_evidence(r):return False
    a,b=r.get('start_odom_pose'),r.get('final_odom_pose');p,e=r.get('start_world_xy'),r.get('final_world_xy');travel=r.get('odometry_travel_m')
    if not all(vec(v,3) for v in (a,b,r.get('start_pose'),r.get('final_pose'))) or not all(vec(v,2) for v in (p,e,r.get('target_world_xy'))):return False
    return (.10<=dxy(a,b)<.30 and isinstance(travel,(int,float)) and math.isfinite(travel) and .05<=travel<=.40 and dxy(p,e)<=.40)

def partial_state(r,state,clock):
    require(partial_ok(r),'SHORT_TRANSIT_UNVERIFIED')
    require(type(clock) is int and clock>0,'BAD_CLOCK')
    p,e,t=(r[k] for k in ('start_world_xy','final_world_xy','target_world_xy'))
    out=selected_state(state,t,p);h=out.get('visited_world_xy',[]);epoch=out['epoch_visited_world_xy']
    require(all(vec(v,2) for v in h+epoch) and (not h or dxy(h[-1],p)<=.60) and dxy(epoch[-1],p)<=.60,'SHORT_TRANSIT_HISTORY')
    require(not h or dxy(h[-1],e)<=.60,'SHORT_TRANSIT_DISCONTINUITY')
    count=out.get('rotation_replans',0)+1;require(count<=MAX_ROTATION_REPLANS,'SHORT_TRANSIT_BUDGET_EXHAUSTED')
    # Preserve actual position separately; do not create a loop-history waypoint or count progress.
    return dict(out,anchor_world_xy=t,visited_world_xy=h or [p],deferred_world_xy=r.get('deferred_world_xy',[]),rotation_replans=count,short_transit_checkpoint=e,resume_guard={'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock})

def migrate_a6(m,state,meta):
    rows=m.get('segments',[]);require(m.get('architecture')=='persistent_runtime_A6' and m.get('status')=='NO_PHYSICAL_PROGRESS' and len(rows)>=2,'NOT_A6_SHORT_TRANSIT')
    r,prev=rows[-1],rows[-2];g=state.get('resume_guard',{});clock=int(meta['receipt_clock_ns'])
    require(r.get('status')=='NO_PHYSICAL_PROGRESS' and partial_ok(r) and stop_evidence(prev),'A6_SHORT_TRANSIT_NOT_VERIFIED')
    require(prev.get('status')=='TF_SHIFT_ROTATION_REPLAN' and same(state.get('anchor_world_xy'),r.get('target_world_xy')) and same(prev.get('target_world_xy'),r.get('target_world_xy')),'A6_TARGET_CHAIN')
    require(pose_close(prev.get('final_pose'),r.get('start_pose')) and pose_close(prev.get('final_odom_pose'),r.get('start_odom_pose')) and pose_close(g.get('pose'),r.get('start_pose')) and pose_close(g.get('odom'),r.get('start_odom_pose')),'A6_POSE_CHAIN')
    require(clock>int(g['clock_ns'])>0 and dxy(meta['map_chassis_xyz'],r['start_pose'])<=.10,'A6_SNAPSHOT_CHAIN')
    require(state.get('deferred_world_xy')==r.get('deferred_world_xy'),'A6_DEFERRED_CHAIN')
    out=partial_state(r,state,clock);out['migration']=PARTIAL;return out
