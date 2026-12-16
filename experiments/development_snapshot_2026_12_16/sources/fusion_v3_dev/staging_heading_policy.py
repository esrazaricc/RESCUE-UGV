"""Staging orientation and explicit, bounded recovery from a terminal progress abort."""
import math

def angle(a): return abs(math.atan2(math.sin(a),math.cos(a)))
def arrival_heading(points, lookback=.25):
    # Look back along the actual planned polyline, not the hypothetical global route.
    p=[tuple(map(float,q[:2])) for q in points]
    if len(p)<2 or not all(math.isfinite(v) for q in p for v in q):raise ValueError('INVALID_PATH')
    end=p[-1]; remaining=lookback; ref=None
    for a,b in zip(reversed(p[:-1]),reversed(p[1:])):
        d=math.dist(a,b)
        if d<1e-7:continue
        if remaining<=d:
            ref=tuple(b[i]+(a[i]-b[i])*remaining/d for i in range(2));break
        remaining-=d;ref=a
    if ref is None or math.dist(end,ref)<.10:raise ValueError('PATH_TANGENT_UNCERTAIN')
    return math.atan2(end[1]-ref[1],end[0]-ref[0])

def recover_progress_abort(mission,state,clock_ns):
    # This is not success. Resume only after a terminal abort close to an approved staging point.
    rows=mission.get('segments',[])
    if not rows:raise ValueError('NO_HISTORY')
    r=rows[-1];g=r.get('goal',{});s=r.get('route_safety',{})
    def require(ok,why):
        if not ok:raise ValueError(why)
    require(mission.get('status')==r.get('status')=='PREFIX_NOT_REACHED' and r.get('action_status')==6 and r.get('action_error_code')==105 and r.get('final_idle_verified') is True and not r.get('error'),'NOT_VERIFIED_PROGRESS_ABORT')
    require(r.get('arrived_count')==0 and r.get('semantic_confirmed') is False and s.get('known_footprint_verified') is True and s.get('escape_used') is False and s.get('minimum_clearance_m',0)>=1 and g.get('strict_known_route') is True,'PRIOR_ROUTE_NOT_VERIFIED')
    p=r['final_pose'];o=r['final_odom_pose'];w=r['final_world_xy'];anchor=state['anchor_world_xy'];visited=state['visited_world_xy']
    require(all(len(q)==n and all(math.isfinite(x) for x in q) for q,n in [(p,3),(o,3),(w,2),(anchor,2),(r['target_world_xy'],2),(r['start_world_xy'],2)]),'INVALID_POSE')
    require(bool(visited) and math.dist(anchor,r['target_world_xy'])<1e-6 and math.dist(visited[-1],r['start_world_xy'])<=.60,'HISTORY_MISMATCH')
    require(math.dist(p[:2],[g['x'],g['y']])<=.15 and .30<=r.get('net_motion_m',0)<=6 and 0<clock_ns,'NOT_NEAR_VERIFIED_STAGING_POINT')
    return {'anchor_world_xy':anchor,'visited_world_xy':visited+[w],'resume_guard':{'pose':p,'odom':o,'clock_ns':clock_ns},'previous_progress_abort':True}
