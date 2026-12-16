from pathlib import Path
import sys,os,math,json,hashlib,shutil,types,subprocess,fcntl
here=Path(__file__).resolve().parent
ev=here/'evidence'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok:raise RuntimeError('HOLD '+msg)
tid='blind-0f086e6a20f9'
session=read(ev/'session.json')
passed=read(ev/'passed.json')
goal=passed['goal']
proof=read(ev/(tid+'.json'))
need(passed['status']=='PLAN_ONLY_PASSED' and passed['motion_authorized'] is False and len(passed['checks'])==2 and all(c['validation']['hint_clearance_ok'] and c['validation']['known_footprint_verified'] for c in passed['checks']),'INVALID_EVIDENCE')
need(any(math.dist(x['goal'][:2],goal[:2])<1e-6 and x['reason']=='REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE' and abs(x['nav_tangent_rad']-goal[2])<1e-6 for x in proof['recovery']),'WRONG_OPTION')
need(sha(ev/(tid+'.snapshot.zip'))==proof['stopped_snapshot_sha256'],'ARCHIVE')
print('R135 STOP',tid,proof['status'],'R16 PLAN',goal)
if sys.argv[1]=='--check':sys.exit(0)
out=Path(sys.argv[2])
stack=Path(sys.argv[3])/'stack'
sys.path.insert(0,str(stack));sys.path.append(os.environ['EXTRA_SITE'])
import live13 as live
from guidance13 import inventory,outside
home=Path.home()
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
    need(read(lock)['task_id']==tid and not (state/(tid+'.cancel')).exists(),'STOP_CHANGED')
    need(all(not p.is_symlink() for p in (task,snap,lock)),'SYMLINK')
    need((state/'stage135.started').read_text().strip()==str(home/'R135_qkf8jzXM'),'HISTORY')
verify()
need(sha(task)==sha(ev/task.name) and sha(snap)==proof['stopped_snapshot_sha256'],'STOP_EVIDENCE_CHANGED')
need(proof['final_idle_verified'] and proof['terminal_stop']['verified'] and not proof['failed_guards'] and proof['action_status']==4 and proof.get('victim') is None,'STOP_UNVERIFIED')
need(outside([proof['final_pose'][:2],goal[:2]],inventory()),'HINT_MARGIN')
os.environ['RESCUE_R111_STATE']=str(state)
mutex=(old/'navigation.lock').open('a')
fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
print('CURRENT_SESSION',state,'LOCK',tid)
if sys.argv[1]!='--execute-sim':raise RuntimeError('EXPLICIT_SIM_ONLY')
for f in (task,snap,lock):shutil.copyfile(f,out/('before_'+f.name))
verify()
nav=stack/'nav'
cmd=[sys.executable,str(nav/'supervisor_nav/supervisor_nav.py'),'--state-dir',str(state),'replan-stopped',tid,'--stack',str(nav)]
with (out/'replan.log').open('w') as log:
    r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
verify()
d=read(task)
print('REPLAN',d['status'],d.get('recovery_error'),[(a['status'],a.get('reason')) for a in d['recovery']])
for f in (task,snap):shutil.copyfile(f,out/('after_'+f.name))
need(r.returncode==0 and d['status']=='STOPPED_ALTERNATIVE_PLANNED','REPLAN_NOT_VERIFIED')
def authorize(action,g):
    verify()
    x,s,_=live.verified(tid,state)
    need(s==snap and math.dist(g,goal)<1e-5 and g==x,'GOAL_CHANGED')
    need(action in ('plan','start'),'ACTION')
    if action=='start':
        with (state/'r161.started').open('x') as f:f.write(str(out))
live.session_check=authorize
live.args=types.SimpleNamespace(history=None)
try:
    live.live(out,True,tid,1,0)
finally:
    print('LOCK_AFTER',read(lock) if lock.exists() else None)
    if (out/'events.jsonl').exists():
        for line in (out/'events.jsonl').read_text().splitlines():
            e=json.loads(line)
            if e.get('status')!='STAGE_RESULT':continue
            for ext in ('.json','.snapshot.zip'):
                src=state/(e['task']+ext)
                if src.exists():shutil.copyfile(src,out/src.name)
events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
need([e['status'] for e in events[-2:]]==['STAGE_VERIFIED','STAGE_LIMIT'] and not lock.exists(),'REVIEW_EVENTS')
print('ONE_STAGE_VERIFIED NO_MORE_MOTION')
