"""Mission history only. No safety authorization, no arrival claims."""
import math
from mission_progress_policy import classify, CONTINUE, vec, dxy, angle

RADIUS=.45

def history_decision(r, visited):
    """A close endpoint is not a revisit of the just-departed location.
    For sub-radius moves require independently recorded odometry and target gain.
    Older locations still count as revisits. Never convert an action abort.
    """
    if classify(r,None,r.get('final_stop_zone_verified') is True) not in CONTINUE:
        return 'UNVERIFIED_PROGRESS'
    start=r['start_world_xy'];end=r['final_world_xy'];target=r['target_world_xy']
    if not all(vec(x,2) for x in [start,end,target,*visited]):return 'INVALID_HISTORY'
    if visited and dxy(start,visited[-1])>.60:return 'HISTORY_DISCONTINUITY'
    if any(dxy(end,v)<RADIUS for v in visited[:-1]):return 'OLDER_POSITION_REVISIT'
    close=dxy(end,start)<RADIUS or bool(visited and dxy(end,visited[-1])<RADIUS)
    if close:
        if (dxy(start,end)<.25 or dxy(start,target)-dxy(end,target)<.15):
            return 'SHORT_MOVE_WITHOUT_TARGET_GAIN'
        return 'SHORT_FORWARD_PROGRESS'
    return 'NEW_POSITION'

def migrate_repeat(m,state,clock_ns):
    def req(x,msg):
        if not x:raise ValueError(msg)
    rows=m.get('segments',[]);req(len(rows)>=2,'MIGRATION_REQUIRES_HISTORY')
    p,r=rows[-2:];h=state['visited_world_xy'];anchor=state['anchor_world_xy']
    req(m.get('status')==r.get('status')=='REPEATED_POSITION_STOP','NOT_REPEATED_POSITION_STOP')
    req(p.get('status') in CONTINUE and p.get('final_idle_verified') is True and p.get('final_stop_zone_verified') is True,'PREVIOUS_SEGMENT_UNVERIFIED')
    req(r.get('action_status')==4 and r.get('action_error_code')==0 and r.get('final_idle_verified') is True and r.get('final_stop_zone_verified') is True and not r.get('error') and not r.get('stop_error'),'LAST_SEGMENT_UNVERIFIED')
    req(r.get('arrived_count')==0 and r.get('semantic_confirmed') is False,'INVALID_ARRIVAL_STATE')
    diag=r.get('final_stop_diagnostic',{});term=r.get('route_safety',{}).get('terminal_regions',[])
    req(diag.get('verified') is True and diag.get('map_guard_verified') is True and 0<=r.get('final_path_deviation_m',999)<=.25 and diag.get('obstacle_clearance_lower_m',0)>=1.3 and len(term)==2 and all(x.get('verified') is True and x.get('radius_m')==.25 for x in term),'A2_STOP_EVIDENCE_MISSING')
    req(h and dxy(h[-1],p['final_world_xy'])<=1e-6 and dxy(anchor,r['target_world_xy'])<=1e-6 and dxy(p['final_odom_pose'],r['start_odom_pose'])<=.10 and dxy(p['final_pose'],r['start_pose'])<=.10,'MIGRATION_HISTORY_MISMATCH')
    req(dxy(r['final_pose'],[r['goal']['x'],r['goal']['y']])<=.25 and angle(r['final_pose'][2]-r['goal']['yaw'])<=.25 and clock_ns>0,'MIGRATION_RESIDUAL_REJECTED')
    req(history_decision(r,h)=='SHORT_FORWARD_PROGRESS','NOT_SHORT_FORWARD_PROGRESS')
    return {'anchor_world_xy':anchor,'visited_world_xy':h+[r['final_world_xy']],'resume_guard':{'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock_ns},'migration':'SHORT_FORWARD_PROGRESS'}
