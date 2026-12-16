"""One additional Supervisor recovery option from a newly executed plan-only job."""
import sys,math,fcntl,json,hashlib,time
from pathlib import Path
from search63 import NAV
sys.path.insert(0,str(NAV/'supervisor_nav'))
from supervisor_nav import Task

def check(ok,why):
    if not ok:raise ValueError(why)

def admit(base,mem,plan,goal,snap,queue,run,issued):
    pred=Task(base,mem['task'])
    fresh=Task(base,plan['task_id'])
    with (base/'navigation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=pred.read()
        check(json.loads(pred.interlock.read_text())['task_id']==pred.ident,'LOCK_CHANGED')
        check(d==mem['report'] and d['status']=='STOPPED_ALTERNATIVE_PLANNED'
              and d['final_idle_verified'] and d['terminal_stop']['verified']
              and d['action_status']==5 and d['interruption']=='SUPERVISOR_CANCEL'
              and not d['motion_authorized'] and d['victim'] is None,'STOP_CHANGED')
        check(snap.resolve()==Path(d['stopped_snapshot']).resolve()
              and hashlib.sha256(snap.read_bytes()).hexdigest()==d['stopped_snapshot_sha256'],'SNAPSHOT_CHANGED')
        check(0<=time.monotonic()-issued<20 and fresh.read()==plan and not fresh.cancel_at()
              and plan['status']=='PLAN_ONLY_PASSED' and plan['restart_required'] is True
              and plan['goal']==goal and plan['victim'] is None and not plan['motion_authorized'],'INVALID_PLAN')
        check(len(plan['checks'])==2 and math.dist(d['final_pose'][:2],goal[:2])<=1.41,'INVALID_STAGE')
        for c in plan['checks']:
            v=c['validation']
            check(c['accepted'] and v['known_footprint_verified'] and not v['escape_used']
                  and v['minimum_clearance_m']>=1 and v['route_length_m']<=1.8
                  and v['slam_route'] and v['target_standoff'] and len(v['terminal_regions'])==2
                  and all(t['verified'] for t in v['terminal_regions']),'ROUTE_CHECK_FAILED')
            check(all(math.dist(pt,row['hint_map'])>=2.30+row['radius'] for row in queue['rows']
                      for pt in v['path_xy_m']),'NEAR_AIR_CANDIDATE')
        (run/'stop_before.json').write_bytes(pred.status.read_bytes())
        revised=dict(d,recovery=[*d['recovery'],dict(goal=goal,status=plan['status'],checks=plan['checks'],
                     plan_task=fresh.ident,source='LIVE_VIEW67',snapshot_sha256=d['stopped_snapshot_sha256'])])
        pred.publish(revised)
        try:
            fresh.validate_restart(pred.ident,snap,goal,None)
        except Exception:
            pred.publish(d)
            raise
