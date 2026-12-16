import sys,json,os,hashlib,math,zipfile,io,types,fcntl,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
home=Path.home()
stack=Path(sys.argv[3])/'stack';sys.path[:0]=[str(stack),str(stack/'nav')]
from viewplan import options,error
from guidance13 import inventory
targets=inventory()
hint=next(t['map_hint'] for t in targets if t['id']=='A003')
ev=Path('evidence')
tid='blind-cd5ea891f166'
def need(ok,msg):
    if not ok:raise RuntimeError('HOLD '+msg)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
session=read(ev/'session.json')
proof=read(ev/(tid+'.json'))
need(proof['status']=='REACHED_AND_STOPPED' and proof['final_idle_verified'] and proof['terminal_stop']['verified'] and not proof['restart_required'] and not proof['failed_guards'],'PRIOR_STAGE')
snap=ev/(tid+'.snapshot.zip')
need(sha(snap)==proof['stopped_snapshot_sha256'],'SNAPSHOT')
past=[proof['live_start_pose'],[1.32208,-.27808],[0.,0.]]
if sys.argv[1]=='--check':
    with zipfile.ZipFile(snap) as z:
        m=json.loads(z.read('MAP_REPORT.json'))
        a=dict(np.load(io.BytesIO(z.read('SLAM_MAP.npz'))))
    p=m['map_chassis_xyz']
    print('BEARING_ERROR_DEG',math.degrees(error(p,proof['final_pose'][2],hint)))
    first=options(a,m,past,None,{},targets,True)
    need(first,'NO_SETUP')
    print('STAGE1',first[0])
    m['map_chassis_xyz']=[*first[0][:2],0.]
    second=options(a,m,past+[p],None,{},targets,False)
    need(second,'NO_VIEW')
    print('STAGE2_PREVIEW',second[0],'ANGLE',math.degrees(error(second[0],second[0][2],hint)))
    sys.exit(0)
need(sys.argv[1]=='--execute-sim','SIM_ONLY')
out=Path(sys.argv[2])
sys.path.append(os.environ['EXTRA_SITE'])
import live13 as live
state=home/('.rescue_nav_sim_'+session['boot']+'_'+str(session['start']))
old=home/'.rescue_nav_r111.iXAoE6'
lock=state/'stop_interlock.json'
task=state/(tid+'.json')
snap=state/(tid+'.snapshot.zip')
def verify():
    need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==session['boot'],'NEW_BOOT')
    need(not state.is_symlink() and state.is_dir(),'STATE')
    need(Path((home/'R111_STATE_DIR.txt').read_text().strip())==old and sha(old/'stop_interlock.json')==session['lock_sha256'],'OLD_STATE_CHANGED')
    for name,pid,token in [('gazebo',session['pid'],'rescue_thermal_world_optimized_v1.sdf'),('bridge_motor',1467,'/model/rescue_ugv/cmd_vel')]:
        f=home/'rescue_v4_live/Sevde_Simulasyon_Yonetimi_v4/.run'/(name+'.pid')
        n,grp,tick=map(int,f.read_text().split())
        proc=Path('/proc')/str(n)
        need(n==pid and proc.exists(),'SESSION_CHANGED')
        stat=(proc/'stat').read_text().rsplit(') ',1)[1].split()
        cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        need(int(stat[2])==grp and int(stat[19])==tick and token in cmd,'MANAGER_MISMATCH')
        if name=='gazebo':need(tick==session['start'] and 'gz sim -s' in cmd,'GAZEBO_CHANGED')
    need(not os.path.lexists(lock) and not (state/(tid+'.cancel')).exists(),'STOP_LOCK_OR_CANCEL')
    need(all(not p.is_symlink() for p in (task,snap,lock)),'SYMLINK')
    need((state/'r161.started').read_text().strip()==str(home/'R161_Ce5Z1BUH'),'HISTORY')
verify()
need(sha(task)==sha(ev/task.name) and sha(state/snap.name)==proof['stopped_snapshot_sha256'],'HISTORY_CHANGED')
os.environ['RESCUE_R111_STATE']=str(state)
mutex=(old/'navigation.lock').open('a')
fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
allowed=[];rounds=0;started=0
def propose(a,m,visited,cm,stats):
    global rounds,allowed
    verify()
    need(rounds==started and rounds<2,'PHASE')
    if not rounds:
        pose=proof['final_pose']
        yaw=Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2]
        need(math.dist(pose[:2],m['map_chassis_xyz'][:2])<=.10 and abs(math.remainder(yaw-pose[2],math.tau))<=math.radians(5),'POSE_CHANGED')
    goals=options(a,m,visited+past,cm,stats,targets,not rounds)
    allowed=[g[:2] for g in goals]
    rounds+=1
    return m['map_chassis_xyz'][:2],goals
def view_ok(step,g,rep):
    if step==0:return True
    return max(error(g,y,hint) for y in (g[2],rep['nav_tangent_rad']))<=math.radians(14)
def session_check(action,g):
    global started
    verify()
    need(g[:2] in allowed and started+1==rounds and started<2,'UNEXPECTED_TARGET')
    if action=='start':
        if started:need(error(g,g[2],hint)<=math.radians(14),'YAW_CHANGED')
        else:
            with (state/'r162.started').open('x') as f:f.write(str(out))
        started+=1
live.session_check=session_check
live.view_ok=view_ok
live.proposals=propose
live.args=types.SimpleNamespace(history=None)
live.transit=lambda *_:[]
try:live.live(out,True,None,2,0)
finally:
    print('LOCK_AFTER',read(lock) if lock.exists() else None)
    events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()] if (out/'events.jsonl').exists() else []
    for e in events:
        if e.get('status')!='STAGE_RESULT':continue
        for ext in ('.json','.snapshot.zip'):
            src=state/(e['task']+ext)
            if src.exists():shutil.copyfile(src,out/src.name)
        data=read(state/(e['task']+'.json'))
        pose=data.get('final_pose')
        if pose:print('ACTUAL_END',pose,'A003_HINT_ANGLE_DEG',round(math.degrees(error(pose,pose[2],hint)),2))
    print('VERIFIED_STAGES',sum(e['status']=='STAGE_VERIFIED' for e in events))
    if (out/'tracks.jsonl').exists():
        frames=[json.loads(s) for s in (out/'tracks.jsonl').read_text().splitlines()]
        print('CAMERA_FRAMES',len(frames),'WITH_CANDIDATE',sum(r['candidates']>0 for r in frames))
need(events and events[-1]['status']=='STAGE_LIMIT' and not lock.exists(),'REVIEW_EVENTS')
