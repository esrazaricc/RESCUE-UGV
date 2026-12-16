import sys,os,json
from pathlib import Path
root=Path(os.environ['manager'])
world=os.environ['RESCUE_WORLD_FILE']
pids=[]
for f in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        if f.stat().st_uid!=os.getuid():continue
        cmd=f.read_bytes().replace(b'\0',b' ').decode(errors='replace').strip()
    except OSError:continue
    if cmd.startswith('gz sim ') or '/ros_gz_bridge/parameter_bridge ' in cmd or 'rescue_nav2_low_lidar_rpp.launch.py' in cmd and 'ros2 launch' in cmd:
        pids.append((int(f.parent.name),cmd))
def get_session():
    try:
        pid,group,start=map(int,(root/'.run/gazebo.pid').read_text().split())
        path=Path('/proc')/str(pid)
        st=(path/'stat').read_text().rsplit(') ',1)[1].split()
        if int(st[19])!=start or int(st[2])!=group:return None
        cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
        if not cmd.startswith('gz sim -s ') or world not in cmd:sys.exit('HOLD DIFFERENT_WORLD')
        return (pid,start)
    except FileNotFoundError:return None
v=get_session()
print('MANAGED',v,'RELATED_PIDS',[p for p,c in pids],file=sys.stderr)
if not v and pids:sys.exit('HOLD EXISTING_SIM_OR_BRIDGE')
if v and any(p!=v[0] and c.startswith('gz sim -s ') for p,c in pids):sys.exit('HOLD MULTIPLE_WORLDS')
if not v and sys.argv[1]=='verify':sys.exit('HOLD NO_MANAGED_GAZEBO')
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
f=Path(__file__).with_name('session.json')
base=Path.home()/('.rescue_nav_sim_'+boot+'_'+str(v[1]))
if base.is_symlink():sys.exit('HOLD SESSION_LINK')
lock=base/'stop_interlock.json'
if lock.is_symlink():sys.exit('HOLD LOCK_LINK')
identity=dict(boot=boot,pid=v[0],start=v[1],session_dir=base.name,exists=base.is_dir(),
              session_lock=json.loads(lock.read_text()) if lock.exists() else None)
if f.exists():
    if json.loads(f.read_text())!=identity:sys.exit('HOLD SESSION_CHANGED')
else:f.write_text(json.dumps(identity))
print('SESSION',identity,'R192_PID_START_MATCH',v==(2569,334793))

