"""Target scheduling and evidence-only migration. No motion or arrival authorization."""
import math
from mission_progress_policy import CONTINUE, vec, dxy, angle, route_verified

def require(ok, message):
    if not ok: raise ValueError(message)

def ordered_plans(ranked, rows, anchor):
    ids=[r['frame_local_id'] for r in rows]
    require(len(set(ids))==len(ids),'DUPLICATE_FRAME_IDS')
    require(all(vec(r['world_xy_m'],2) for r in rows),'BAD_WORLD_TARGET')
    require(len({p['id'] for p in ranked})==len(ranked),'DUPLICATE_PLAN_IDS')
    active=None
    if anchor is not None:
        matches=[r['frame_local_id'] for r in rows if dxy(r['world_xy_m'],anchor)<=.50]
        require(len(matches)==1,'AERIAL_TARGET_ASSOCIATION_UNCERTAIN')
        active=matches[0]
    for p in ranked:
        require(p['id'] in ids and math.isfinite(p['hypothesis_length_m']) and p['hypothesis_length_m']>=0,'INVALID_GUIDE')
    return sorted(ranked,key=lambda p:(p['id']!=active,p['hypothesis_length_m'],p['id']))

def deferred_after_attempt(deferred, previous, chosen, failed):
    out=[list(v) for v in deferred]
    for v in failed:
        if not any(dxy(v,w)<=.50 for w in out):out.append(list(v))
    if previous is not None and chosen is not None and dxy(previous,chosen)>.50 and not any(dxy(previous,w)<=.50 for w in out):out.append(list(previous))
    if chosen is not None:out=[v for v in out if dxy(v,chosen)>.50]
    return out

def same_target_no_progress(results):
    if len(results)<3:return False
    rows=results[-3:]
    if any(r.get('status') not in CONTINUE or not vec(r.get('target_world_xy'),2) for r in rows):return False
    a=rows[0]['target_world_xy']
    return all(dxy(a,r['target_world_xy'])<=.50 for r in rows) and rows[-1]['hypothesis_length_m']>=rows[0]['hypothesis_length_m']-.30

def migrate_blocked(m,state,meta):
    """Last segment made no dispatch; previous successful movement must be independently evidenced."""
    rows=m.get('segments',[]);require(len(rows)>=2,'NO_PREVIOUS_MOVEMENT')
    p,r=rows[-2:];guard=state.get('resume_guard',{});h=state.get('visited_world_xy',[]);a=state.get('anchor_world_xy')
    require(m.get('status')==r.get('status')=='NO_VERIFIED_FORWARD_PREFIX','WRONG_MIGRATION_STATUS')
    require(r.get('final_idle_verified') is True and not r.get('error') and not r.get('stop_error') and not r.get('goal') and r.get('action_status') is None and r.get('action_error_code') is None and not r.get('command_trace') and r.get('arrived_count')==0 and r.get('semantic_confirmed') is False,'LAST_SEGMENT_NOT_STATIONARY')
    require(p.get('status') in CONTINUE and p.get('action_status')==4 and p.get('action_error_code')==0 and p.get('final_idle_verified') is True and p.get('final_stop_zone_verified') is True and not p.get('error') and not p.get('stop_error') and p.get('arrived_count')==0 and route_verified(p),'PREVIOUS_MOVEMENT_UNVERIFIED')
    diag=p.get('final_stop_diagnostic',{});term=p.get('route_safety',{}).get('terminal_regions',[])
    require(diag.get('verified') is True and diag.get('map_guard_verified') is True and diag.get('obstacle_clearance_lower_m',0)>=1.3 and 0<=p.get('final_path_deviation_m',999)<=.25 and len(term)==2 and all(t.get('verified') is True and t.get('radius_m')==.25 for t in term),'PREVIOUS_STOP_EVIDENCE_MISSING')
    require(vec(a,2) and h and all(vec(v,2) for v in h) and vec(p.get('target_world_xy'),2) and vec(p.get('final_world_xy'),2) and vec(r.get('start_world_xy'),2) and dxy(a,p['target_world_xy'])<=1e-6 and dxy(h[-1],p['final_world_xy'])<=1e-6 and dxy(h[-1],r['start_world_xy'])<=.60,'HISTORY_MISMATCH')
    for k,gk in [('pose','pose'),('odom_pose','odom')]:
        vals=[p.get('final_'+k),r.get('start_'+k),r.get('final_'+k),guard.get(gk)]
        require(all(vec(v,3) for v in vals),'MISSING_POSE')
        require(all(dxy(vals[0],v)<=.10 and angle(vals[0][2]-v[2])<=math.radians(5) for v in vals[1:]),'STOP_POSE_MISMATCH')
    clock=int(meta['receipt_clock_ns']);require(clock>int(guard['clock_ns'])>0 and dxy(meta['map_chassis_xyz'],r['final_pose'])<=.10,'BAD_SNAPSHOT_CLOCK_OR_POSE')
    return {'anchor_world_xy':list(a),'visited_world_xy':[list(v) for v in h],'deferred_world_xy':state.get('deferred_world_xy',[]),'resume_guard':{'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock},'migration':'BLOCKED_TARGET_REEVALUATION'}
