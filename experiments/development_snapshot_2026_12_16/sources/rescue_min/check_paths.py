"""Simulation only. ComputePathToPose probes with motion disabled."""
import sys,json,math
from types import SimpleNamespace
from pathlib import Path
import go
from enkaz import live_pose
d=Path(sys.argv[1])
robot=list(map(float,(d/'origin.txt').read_text().split()))
p=live_pose()
if math.dist(p[:2],robot[:2])>.1 or abs(math.remainder(p[2]-robot[2],2*math.pi))>.1:
    raise RuntimeError('MAP_ORIGIN_MISMATCH')
out={}
def log(event,**kw):
    line=json.dumps(dict(event=event,**kw))
    print(line,flush=True)
    with (d/'events.jsonl').open('a') as f:print(line,file=f)
for name,row in json.loads((d/'reach.json').read_text()).items():
    if not row['goals']:continue
    x,y=row['target']
    go.goals=lambda *_: iter(row['goals'])
    args=SimpleNamespace(x=x,y=y,room=False,execute_sim=False)
    rec=dict(target=[x,y],sent=0,remaining_m=None)
    try:rec['result']=go.run(args,log,rec)
    except Exception as e:rec['result']=str(e)
    log('SUMMARY',victim=name,**rec)
    out[name]=rec
    (d/'result.json').write_text(json.dumps(out,indent=2))
    if rec['result'] not in ('PLAN_OK','NO_VALID_GOAL'):break
