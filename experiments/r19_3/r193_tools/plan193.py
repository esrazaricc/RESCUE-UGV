import os,json,sys,subprocess,io,math,zipfile,uuid,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path.cwd()))
nav=Path.cwd()/'nav'
sys.path.insert(0,str(nav))
from registration_geometry_v1 import run
from registration_snapshot_v1 import map_snapshot
from guidance13 import rank,inventory,outside

def check(b,msg):
    if not b:raise RuntimeError(msg)
def main(out,offline):
    def save(name,x):(out/name).write_text(json.dumps(x,indent=2,allow_nan=False))
    def load(name):return json.loads((out/name).read_text())
    inv=load('inventory.json')
    check(inv['frame']=='world' and inv['motion_authorized'] is False and inv['unique_frames']>0,'INVENTORY')
    rows=[r for r in load('rows.json') if 'cameras' in r]
    check(rows and inv['queue'],'NO_CALIBRATED_CANDIDATES')
    row=rows[-1]
    save('AERIAL_CANDIDATES_V1.json',dict(samples=[row]))
    if offline:
        m=load('streams.json')['map']
        m.update(frame_id='map',map_chassis_quat=m['quat'],receipt_clock_ns=m['tf_stamp_ns'])
        with np.load(out/'SLAM_MAP.npz') as z:a=dict(z)
    else:
        check(inv['source']=='GAZEBO_ROS_CAPTURE','LIVE_CAPTURE_REQUIRED')
        a,m=map_snapshot()
        np.savez_compressed(out/'SLAM_MAP.npz',**a)
    save('map_meta.json',m)
    age=(m['receipt_clock_ns']-row['stamps_ns']['depth'])/1e9
    print('MAP',a['grid'].shape,'POSE',m['map_chassis_xyz'],'AIR_AGE_S',age)
    check(0<=age<=10 and abs(m['receipt_clock_ns']-m['tf_stamp_ns'])<=2.5e9,'STALE_OR_RESET')
    for r in rows:
        check(0<r['stamps_ns']['depth']<=row['stamps_ns']['depth'],'INVALID_FRAME_TIME')
        for key in ('target_from_optical_translation_m','target_from_optical_quaternion_xyzw','intrinsics'):
            check(np.allclose(r['cameras']['depth'][key],row['cameras']['depth'][key],atol=1e-5,rtol=0),'AERIAL_FRAME_CHANGED')
    reg=run(out);save('registration.json',reg)
    print(reg['status'],'P90_M',round(reg['p90_nn_error_m'],4),'MATCH',round(reg['within_025_fraction'],4))
    check(reg['status']=='GEOMETRY_CANDIDATE','UNCERTAIN_GEOMETRY')
    tf=reg['world_from_map'];R=Rotation.from_euler('z',tf['yaw_deg'],degrees=True).as_matrix()[:2,:2]
    grid=a['grid'];origin=a['origin_xyz'][:2];rot=Rotation.from_quat(a['origin_quaternion']).as_matrix()[:2,:2]
    hints=[]
    for t in inv['queue']:
        q=R.T@(np.array(t['xy'])-tf['xy_m'])
        x,y=np.floor(rot.T@(q-origin)/float(a['resolution'])).astype(int)
        cell='OUTSIDE' if not (0<=x<grid.shape[1] and 0<=y<grid.shape[0]) else {0:'FREE',-1:'UNKNOWN',100:'OCCUPIED'}.get(int(grid[y,x]),'OTHER')
        hints.append(dict(id=t['id'],map_hint=q.tolist(),world=t['xy'],radius_m=t['radius95_max_m'],straight_m=round(math.dist(q,m['map_chassis_xyz'][:2]),3),cell=cell))
    hints.sort(key=lambda x:x['straight_m'])
    for t in hints:print(t['id'],t['cell'],t['straight_m'],'m',np.round(t['map_hint'],3))
    save('review.json',dict(candidates=hints,registration_validated=False,motion_authorized=False))
    os.environ['R19_QUEUE']=str(out/'review.json')
    stats={};goals=rank(a,m,inventory(),[],None,stats)
    save('rank.json',dict(stats=stats,goals=goals,motion_authorized=False))
    for item in stats.get('queue',[]):print('VIEW',item)
    print('PURPOSE',stats.get('purpose'),'LOCAL_OPTIONS',len(goals),'SELECTED',stats.get('selected'),stats.get('hold',''))
    check(goals,'NO_LOCAL_STAGE')
    if offline:print('ARCHIVE_CHECK_ONLY NO_NAV2');return
    buf=io.BytesIO();np.savez_compressed(buf,**a)
    with zipfile.ZipFile(out/'map.zip','x') as z:
        z.writestr('SLAM_MAP.npz',buf.getvalue());z.writestr('MAP_REPORT.json',json.dumps(m))
    matched=False
    try:
        diag=subprocess.run([sys.executable,str(out/'pose193.py'),str(out)],capture_output=True,text=True,timeout=16)
        (out/'pose_check.log').write_text(diag.stdout+diag.stderr)
        matched=diag.returncode==0 and (out/'pose_check.json').is_file() and len(load('pose_check.json')['samples'])==3
        print('POSE_SAMPLES_OK' if matched else 'POSE_DIAGNOSTIC_FAILED',diag.returncode,diag.stdout.strip())
    except subprocess.TimeoutExpired:print('POSE_CHECK_TIMEOUT PLAN_ONLY')
    home=Path.home()
    state=Path((home/'R111_STATE_DIR.txt').read_text().strip()).resolve()
    check(state.parent==home and state.name.startswith('.rescue_nav_r111.') and state.is_dir(),'STATE_DIRECTORY')
    lock=state/'stop_interlock.json'
    def digest():return hashlib.sha256(lock.read_bytes()).hexdigest() if os.path.lexists(lock) else None
    initial=digest()
    print('R111_STOP_LOCK',bool(initial),'PLAN_ONLY')
    baseline=load('before.json')
    check(state.name==baseline['state'] and initial==baseline.get('lock_sha256'),'STOP_STATE_CHANGED')
    print('DIAGNOSTIC_PLAN_ONLY / NO RESTART OR DRIVE')
    plans=[]
    for goal in goals[:4]:
        for attempt in range(2):
            check(digest()==initial,'LOCK_CHANGED')
            tid='blind-'+uuid.uuid4().hex[:12]
            req=tid+'.json'
            save(req,dict(task_id=tid,goal=goal,frame='map'))
            cmd=[sys.executable,str(nav/'supervisor_nav/supervisor_nav.py'),'--state-dir',str(state),'plan','--stack',str(nav),'--request',str(out/req),'--snapshot',str(out/'map.zip')]
            proc=subprocess.run(cmd,capture_output=True,text=True,timeout=75)
            (out/(tid+'.log')).write_text(proc.stderr+'\n'+proc.stdout)
            check(digest()==initial,'LOCK_CHANGED')
            check(proc.stdout.strip(),'NO_SUPERVISOR_REPORT')
            rep=json.loads(proc.stdout.strip().splitlines()[-1])
            check(rep['task_id']==tid and rep['motion_authorized'] is False,'INVALID_PLAN_REPORT')
            print(tid,rep['status'],rep.get('reason'))
            save(tid+'.report.json',rep)
            if initial is not None:check(rep.get('restart_required') is True,'LOCK_NOT_REPORTED')
            if rep['status']=='PLAN_ONLY_PASSED':
                v=rep['checks'][-1]['validation']
                check(proc.returncode==0 and v['hint_clearance_ok'] and outside(v['path_xy_m'],inventory()),'PATH_CHECK')
                check(v['known_footprint_verified'] and v['unknown_footprint_samples']==0,'UNKNOWN_PATH')
                plans.append(dict(task=tid,goal=goal,length_m=v['route_length_m'],clearance_m=v['minimum_clearance_m']))
                print('OPTION',plans[-1])
                break
            reason=rep.get('reason','')
            if reason=='RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE' and not attempt:
                yaw=rep.get('nav_tangent_rad')
                check(isinstance(yaw,(int,float)) and abs(yaw)<=math.pi,'BAD_YAW')
                goal=[*goal[:2],yaw];continue
            check(reason in ('RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE','RuntimeError: ARRIVAL_HEADING_MISMATCH','RuntimeError: NAV2_PREFLIGHT_REJECTED'),'SUPERVISOR_HOLD')
            break
    save('comparison.json',dict(plans=plans,pose_samples_ok=matched,registration_validated=False,motion_authorized=False))
    check(plans,'NO_ACCEPTED_PLAN')
    print('PASSED_OPTIONS',len(plans),'OF',min(len(goals),4),'NO_MOTION')
    check(matched,'POSE_DIAGNOSTIC_INCOMPLETE')
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2]=='offline')
