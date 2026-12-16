from pathlib import Path
import hashlib,json,re,sys,os
out=Path(__file__).parent
home=Path.home()
state=Path((home/'R111_STATE_DIR.txt').read_text().strip()).resolve()
if not(state.parent==home and state.name.startswith('.rescue_nav_r111.') and state.is_dir()):sys.exit('HOLD STATE_DIRECTORY')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=state/'stop_interlock.json'
if lock.is_symlink():sys.exit('HOLD LOCK_SYMLINK')
data={'locked':lock.exists(),'state':state.name,'motion_authorized':False}
if data['locked']:
    task=json.loads(lock.read_text())['task_id']
    if not isinstance(task,str) or not re.fullmatch('[a-zA-Z0-9_-]{1,100}',task):sys.exit('HOLD INVALID_ID')
    p=state/(task+'.json')
    if p.is_symlink() or not p.is_file():sys.exit('HOLD MISSING_TASK')
    t=json.loads(p.read_text())
    if t.get('task_id')!=task:sys.exit('HOLD TASK_MISMATCH')
    data.update(task=task,lock_sha256=sha(lock),task_sha256=sha(p),status=t.get('status'),idle=t.get('final_idle_verified'),terminal=(t.get('terminal_stop') or {}).get('verified'),restart=t.get('restart_required'))
    snap=state/(task+'.snapshot.zip')
    data['snapshot_matches']=snap.is_file() and not snap.is_symlink() and sha(snap)==t.get('stopped_snapshot_sha256')
    data['previous_pose']=t.get('final_pose')
    data['previous_motion_flag']=t.get('motion_authorized')
print('INTERLOCK',data)
(out/(sys.argv[1]+'.json')).write_text(json.dumps(data,indent=2))
if sys.argv[1]=='after':
    if data!=json.loads((out/'before.json').read_text()):sys.exit('HOLD STATE_CHANGED')
    print('STOP_STATE_UNCHANGED / NO RESUME')
if data.get('previous_motion_flag') is True:sys.exit('HOLD PRIOR_MOTION_FLAG')
