"""Replay actual V4 observations; no ROS, no new YOLO inference, no movement."""
import argparse,zipfile,json,io,hashlib
from pathlib import Path
import numpy as np
from mission_core import Track,observation
from sahra_evidence import thermal_surface_evidence
from verification import Corroboration
from policy import Policy,state

def replay(path):
    rows=[];old=Track();new=Corroboration();p=Policy();fail=0;unique=set()
    with zipfile.ZipFile(path) as z:
        r=json.loads(z.read('mission/MISSION_REPORT.json'));lang=p.language(r['prompt'])
        for s in r['steps']:
            i=s['step'];prefix=f'mission/{i:03d}';load=lambda k:np.load(io.BytesIO(z.read(prefix+k+'.npy')),allow_pickle=False)
            d=load('_depth');t=load('_thermal');o=observation(s['boxes'],d,s['pose']);st=s['stamps_ns'];n=old.update(o,st['rgb']);ev=thermal_surface_evidence(t,d,s['boxes'],s['pose']);ev['thermal_stamp_ns']=s['sahra_surface_evidence']['thermal_stamp_ns'];sup,k,ok=new.update(o,ev,st);valid=old.confirmed() and ok
            act=p.decide(lang,state(o['conf'] if o else 0,n,o['distance'] if valid else None,o['bearing'] if o else 0,fail,i,False));rows.append(dict(step=i,original=s['action'],replayed_action=act,thermal_support=sup,corroborated=valid,report_allowed=False if not valid else None,boxes=len(s['boxes']),raw_rgb_sha256=hashlib.sha256(z.read(prefix+'_rgb.png')).hexdigest()))
            if s['execution']=='succeeded':old.clear();new.clear();fail=0
            elif act=='VERIFY':fail=fail+1 if n>=3 and not valid else 0
            unique.add(rows[-1]['raw_rgb_sha256'])
    return dict(no_motion=True,counterfactual_same_observations_not_new_trajectory=True,steps=len(rows),unique_rgb=len(unique),detection_frames=sum(x['boxes']>0 for x in rows),thermal_supported_frames=sum(x['thermal_support'] for x in rows),corroborated_frames=sum(x['corroborated'] for x in rows),original_report_step=15,report_blocked=not rows[15]['corroborated'],rows=rows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('archive');a.add_argument('--out',default='V4_IDENTITY_REPLAY.json');args=a.parse_args();r=replay(args.archive);Path(args.out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'});assert r['report_blocked']
