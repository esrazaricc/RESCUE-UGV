"""New-session exploration preflight. Never submits a movement goal or edits STOP."""
import json, math, time, subprocess, uuid, hashlib, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent / "nav"))
from candidates63 import Cost, proposals, transit, corrected


def stop_evidence(base):
    p=base/'stop_interlock.json'
    if not p.exists(): return {'present':False,'sha256':None,'task_id':None}
    raw=p.read_bytes(); d=json.loads(raw)
    return {'present':True,'sha256':hashlib.sha256(raw).hexdigest(),'task_id':d['task_id']}


def request_plan(root,run,goal,snapshot):
    ident='plan69-'+uuid.uuid4().hex[:12]
    req=run/(ident+'.json')
    req.write_text(json.dumps(dict(frame='map',task_id=ident,goal=goal)))
    command=['/usr/bin/python3',str(root/'nav/supervisor_nav/supervisor_nav.py'),
             'plan','--stack',str(root/'nav'),'--request',str(req),'--snapshot',str(snapshot)]
    p=subprocess.run(command,capture_output=True,text=True,timeout=100)
    (run/(ident+'.log')).write_text(p.stderr)
    (run/(ident+'.out')).write_text(p.stdout)
    result=json.loads(p.stdout.strip().splitlines()[-1])
    if result.get('motion_authorized'):raise RuntimeError('UNEXPECTED_AUTHORIZATION')
    return result


def rank(a,m,cm):
    stats={}
    pose,goals=proposals(a,m,[],cm,stats)
    mode='FRONTIER'
    if not goals:
        goals=transit(a,m,[],[],cm,stats)
        mode='TRANSIT'
    return pose,goals,stats,mode


def preflight(root,run,node,buf,maps,tick,last_value,observed,recent,window):
    from search63 import xyz,quat,ns,stable,snapshot
    from nav2_msgs.srv import GetCostmap
    from rclpy.time import Time
    base=Path.home()/'.rescue_nav_tasks'
    before=stop_evidence(base)
    report=dict(status='BLOCKED',motion_authorized=False,stop_before=before,
                search_complete=False,plan_attempts=[],history_used=False)
    try:
        if observed() or any(recent):
            report['status']='VERIFY_REQUIRED';return report
        client=node.create_client(GetCostmap,'/global_costmap/get_costmap')
        try:
            if not client.wait_for_service(timeout_sec=8.):raise RuntimeError('COSTMAP_UNAVAILABLE')
            f=client.call_async(GetCostmap.Request()); deadline=time.monotonic()+10
            while not f.done():
                tick()
                if time.monotonic()>deadline:raise RuntimeError('COSTMAP_TIMEOUT')
            c=f.result().map; mi=c.metadata
            if c.header.frame_id!='map' or abs(Rotation.from_quat(quat(mi.origin.orientation)).as_euler('xyz')[2])>.001:
                raise RuntimeError('COSTMAP_FRAME')
            g=np.array(c.data,dtype=np.uint8).reshape(mi.size_y,mi.size_x)
            org=xyz(mi.origin.position)[:2]
            np.savez_compressed(run/'costmap.npz',grid=g,resolution=mi.resolution,origin=org)
            cm=Cost(g,mi.resolution,org)
        finally:node.destroy_client(client)
        if observed() or any(recent):report['status']='VERIFY_REQUIRED';return report
        if not maps or not stable(window):raise RuntimeError('STATIONARY_WINDOW_LOST')
        now=node.get_clock().now().nanoseconds
        if not 0<=now-last_value()<=2_000_000_000:raise RuntimeError('SENSOR_STALE')
        m=maps[-1]; tf=buf.lookup_transform('map','rescue_ugv/chassis',Time()); p=m.info.origin
        if m.header.frame_id!='map' or abs(now-ns(tf.header.stamp))>2_500_000_000:raise RuntimeError('MAP_TF_INVALID')
        a=dict(grid=np.array(m.data,dtype=np.int8).reshape(m.info.height,m.info.width),resolution=m.info.resolution,
               origin_xyz=xyz(p.position),origin_quaternion=quat(p.orientation))
        meta=dict(frame_id='map',receipt_clock_ns=now,map_chassis_xyz=xyz(tf.transform.translation),map_chassis_quat=quat(tf.transform.rotation))
        snap=run/'map69.zip';snapshot(a,meta,snap)
        pose,goals,stats,mode=rank(a,meta,cm)
        report.update(pose=pose,alternatives=goals,coverage=stats,mode=mode)
        print('EXPLORE69',json.dumps(dict(mode=mode,pose=pose,alternatives=goals,coverage=stats)),flush=True)
        for goal in goals[:4]:
            if stop_evidence(base)!=before:raise RuntimeError('STOP_LOCK_CHANGED')
            # Supervisor reads the live graph/map and only requests ComputePathToPose.
            result=request_plan(root,run,goal,snap)
            report['plan_attempts'].append(result)
            adjusted=corrected(result,goal,None)
            if adjusted:
                result=request_plan(root,run,adjusted,snap)
                report['plan_attempts'].append(result);goal=adjusted
            print('PLAN69',json.dumps(dict(goal=goal,status=result.get('status'),reason=result.get('reason'))),flush=True)
            if result.get('status')=='PLAN_ONLY_PASSED':
                report.update(status='FRESH_EXPLORATION_PLAN_PASSED',goal=goal);return report
            if result.get('reason') not in ('RuntimeError: NAV2_PREFLIGHT_REJECTED','RuntimeError: ARRIVAL_HEADING_MISMATCH','RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE'):
                report['reason']=result.get('reason','PLAN_FAILED');return report
        report['status']='NO_ACCEPTED_SHORT_PLAN';return report
    except Exception as e:
        report['reason']=f'{type(e).__name__}: {e}';return report
    finally:
        after=stop_evidence(base);report['stop_after']=after;report['stop_unchanged']=after==before
        if after!=before:report['status']='STOP_LOCK_CHANGED'
        (run/'PLAN69.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print('REPORT69',json.dumps({k:v for k,v in report.items() if k!='plan_attempts'},allow_nan=False),flush=True)
