import sys,os,json,math,zipfile,time,uuid,types
from pathlib import Path
if 'EXTRA_SITE' in os.environ:sys.path.append(os.environ['EXTRA_SITE'])
home=Path.home()
import argparse,re,io,hashlib,shutil,traceback
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'nav'))
import numpy as np
from guidance13 import rank,inventory,outside
def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise RuntimeError(msg)
def evidence(state,tid):
    require(re.fullmatch('blind-[0-9a-f]{12}',tid),'TASK_ID')
    d=read(state/(tid+'.json'))
    require(d['task_id']==tid and d['status']=='STOPPED_ALTERNATIVE_PLANNED' and d.get('motion_authorized') is False and d['final_idle_verified'] is True and d['terminal_stop']['verified'] is True and d['action_status'] in (4,5,6) and d.get('victim') is None,'UNVERIFIED_STOP')
    snap=state/(tid+'.snapshot.zip')
    require(not snap.is_symlink() and snap.resolve()==Path(d['stopped_snapshot']).resolve() and hashlib.sha256(snap.read_bytes()).hexdigest()==d['stopped_snapshot_sha256'],'SNAPSHOT_MISMATCH')
    goals=[x['goal'] for x in d['recovery'] if x['status']=='PLAN_ONLY_PASSED']
    require(goals and len(goals[0])==3 and np.isfinite(goals[0]).all(),'MISSING_ALTERNATIVE')
    return d,snap,goals[0]
def session(state):
    require(state==home/'.rescue_nav_r111.iXAoE6' and state.is_dir(),'STATE')
    run=home/'rescue_v4_live/Sevde_Simulasyon_Yonetimi_v4/.run'
    for item,mark in [('gazebo','rescue_thermal_world_optimized_v1.sdf'),('bridge_motor','/model/rescue_ugv/cmd_vel')]:
        pid,grp,tick=map(int,(run/(item+'.pid')).read_text().split())
        proc=Path('/proc')/str(pid)
        st=(proc/'stat').read_text().rsplit(') ',1)[1].split()
        cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        require(int(st[19])==tick and int(st[2])==grp and mark in cmd,item)
        if item=='gazebo':require('gz sim -s' in cmd and pid==7128 and tick==1708313,'NEW_SIM_SESSION')
def main(args,out):
    targets=inventory()
    cap=root.parent/'capture'
    if args.offline:
        m=read(cap/'streams.json')['map']
        m['frame_id']='map'
        with np.load(cap/'SLAM_MAP.npz') as z:a=dict(z)
        st={}
        print('OFFLINE R12 CAPTURE ONLY',rank(a,m,targets,[],None,st),st)
        return
    state=Path((home/'R111_STATE_DIR.txt').read_text().strip())
    require(state==home/'.rescue_nav_r111.iXAoE6' and state.is_dir(),'STATE_MISMATCH')
    lock=state/'stop_interlock.json'
    tid=read(lock)['task_id'] if os.path.lexists(lock) else None
    print('R111_LOCK',tid)
    if tid:
        require(re.fullmatch('blind-[0-9a-f]{12}',tid),'TASK_ID')
        for name in ['stop_interlock.json',tid+'.json',tid+'.snapshot.zip']:
            f=state/name
            if f.is_file() and not f.is_symlink():shutil.copyfile(f,out/name)
        d,snap,goal=evidence(state,tid)
        print('STOP', {k:d.get(k) for k in ('action_status','action_error_code','endpoint_error_m','endpoint_yaw_error_rad','final_pose','failed_guards','interruption')})
        print('SNAPSHOT_OK RECOVERY_ONLY',goal,'BUFFER_OK',outside([d['final_pose'][:2],goal[:2]],targets))
        with zipfile.ZipFile(snap) as z:
            m=json.loads(z.read('MAP_REPORT.json'))
            with np.load(io.BytesIO(z.read('SLAM_MAP.npz'))) as data:a=dict(data)
        stats={}
        options=rank(a,m,targets,[],None,stats)
        print('SHADOW_ONLY',stats,options)
        (out/'shadow.json').write_text(json.dumps(dict(stats=stats,options=options,motion_authorized=False)))
    if not(args.plan or args.execute_sim):
        print('AUDIT_ONLY NO_MOTION')
        return
    require(args.resume_from==tid,'EXPLICIT_RESUME_ID_MISMATCH')
    require(not tid or args.steps==1,'LOCKED_RESUME_SINGLE_STAGE')
    session(state)
    os.environ['RESCUE_R111_STATE']=str(state)
    import live13 as s
    s.session_check=lambda:session(state)
    s.args=types.SimpleNamespace(history=None)
    s.transit=lambda *a:[]
    def propose(a,m,visited,cm,stats):
        goals=rank(a,m,targets,visited,cm,stats)
        return m['map_chassis_xyz'][:2],goals
    s.proposals=propose
    print('LIVE','EXECUTE_SIM' if args.execute_sim else 'PLAN_ONLY','LIMIT',args.steps)
    s.live(out,args.execute_sim,tid,args.steps,0)
    events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
    print('VERIFIED_STAGES',sum(e['status']=='STAGE_VERIFIED' for e in events))
    print('LOCK_AFTER',read(lock) if lock.exists() else None)
    if args.execute_sim:
        require(events[-1]['status']=='STAGE_LIMIT' and sum(e['status']=='STAGE_VERIFIED' for e in events)==args.steps and not lock.exists(),'REVIEW_EVENTS')
    else:require(events[-1]['status']=='PLAN_ONLY_PASSED','REVIEW_PLAN')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    for mode in ['audit','offline','plan','execute-sim']:group.add_argument('--'+mode,action='store_true')
    parser.add_argument('--resume-from')
    parser.add_argument('--steps',type=int,choices=[1,2,3],default=1)
    args=parser.parse_args()
    if args.offline:main(args,None)
    else:
        out=home/'rescue_r13_runs'/('R13_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        out.mkdir(parents=True)
        print('RUN',out)
        try:main(args,out)
        except BaseException:
            (out/'error.txt').write_text(traceback.format_exc())
            raise
        finally:
            dst=Path('/mnt/c/Users/Esra/Downloads')
            dest=(dst if dst.is_dir() else home)/(out.name+'.zip')
            with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
                for f in out.iterdir():
                    if f.is_file() and f.suffix in ['.json','.zip','.jsonl','.out','.log','.txt'] and f.stat().st_size<10000000:z.write(f,f.name)
            print('KANIT',dest)
