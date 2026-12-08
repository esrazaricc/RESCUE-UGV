"""Replay prior recorded detector boxes and depth. No new YOLO inference or robot motion."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from mission_core import observation
from policy import Policy,PROMPT,state

def run(data,comparison):
    p=Policy();lang=p.language(PROMPT);rows=[]
    with zipfile.ZipFile(data) as z,zipfile.ZipFile(comparison) as q:
        r=json.loads(q.read('PERCEPTION_RAPOR.json'))
        for a in r['predictions']:
            d=np.load(io.BytesIO(z.read(a['id']+'/depth_m.npy')),allow_pickle=False)
            o=observation(a['boxes'],d,[0,0,0]);s=state(o['conf'] if o else 0,1 if o else 0,None,o['bearing'] if o else 0)
            rows.append(dict(id=a['id'],split=a['split'],recorded_label=a['target'],candidate=o is not None,depth_candidate=o['distance'] if o else None,first_action=p.decide(lang,s)))
    return dict(source='previous actual YOLO predictions + actual stored depth; no new detector inference; one observation per independent scene view; no motion, no trajectory',n=len(rows),candidate_count=sum(x['candidate'] for x in rows),depth_candidate_count=sum(x['depth_candidate'] is not None for x in rows),actions={a:sum(x['first_action']==a for x in rows) for a in ('EXPLORE','VERIFY','APPROACH','REPORT','STOP')},rows=rows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--comparison',required=True);a.add_argument('--out',required=True);x=a.parse_args();r=run(x.data,x.comparison);Path(x.out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
