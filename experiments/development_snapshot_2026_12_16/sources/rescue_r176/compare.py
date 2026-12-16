from pathlib import Path
import numpy as np
import json,math,sys
from audit import project

def compare(sub):
    plan=json.loads((sub/'look.json').read_text())
    target=plan['target']
    if not (sub/'report.json').exists():return dict(state='MISSING_REPORT')
    report=json.loads((sub/'report.json').read_text())['views']
    rows=[]
    complete=True
    for name,v in plan['views'].items():
        obs=report.get(name,{})
        if not obs or obs['state']=='INCOMPLETE':
            complete=False
            continue
        pose=[*v['world_xy'],v['optical_height_m']-.12,0,0,v['yaw_world']]
        for r in obs['results']:
            for c in r['review']:
                if not c['support'] or not c['warm_n']:continue
                with np.load(sub/f"{name}_{r['stamp']}.npz",allow_pickle=False) as f:
                    _,geo=project(f,pose,c['box'])
                delta=math.dist(geo['surface_xyz_m'][:2],target['world'])
                rows.append(dict(view=name,azimuth=v['azimuth_id'],height=v['optical_height_m'],
                    hint_delta_m=delta,within_hint=delta<=target['radius_m'],geometry=geo,**c))
    rows.sort(key=lambda a:(a['within_hint'],a['ready'],a['confidence']),reverse=True)
    heights={}
    for h in (.33,.60):
        hits=[a for a in rows if a['height']==h and a['within_hint']]
        ready=[a for a in hits if a['ready']]
        heights[str(h)]=dict(supported_angles=len({a['azimuth'] for a in hits}),ready_angles=len({a['azimuth'] for a in ready}),
             best_review_view=hits[0]['view'] if hits else None)
    return dict(state='REVIEW_ONLY' if complete else 'INCOMPLETE',heights=heights,observations=rows)
if __name__=='__main__':
    d=Path(sys.argv[1]);summary={}
    for p in sorted(d.glob('A*/look.json')):
        row=compare(p.parent);summary[p.parent.name]=row
        print(p.parent.name,row['state'],row.get('heights'))
    (d/'summary.json').write_text(json.dumps(dict(targets=summary,confirmed_people=0,motion_authorized=False),indent=2,allow_nan=False))
    print('REVIEW ONLY / NO MOTION')
    if len(summary)!=3 or any(x['state']!='REVIEW_ONLY' for x in summary.values()):sys.exit(2)
