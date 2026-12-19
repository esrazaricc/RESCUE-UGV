"""Post-run check only. Results are never inputs of mission or planning."""
import sys,json,math
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np
from scene_geometry import ET,transform,geometry
def score(d):
    src=Path(__file__).resolve().parent/'v2.sdf'
    targets={}
    for m in ET.parse(src).findall('world/model'):
        if not m.get('name').startswith('victim_'):continue
        l=m.find('link');vis=l.find('visual')
        t=transform(m)@transform(l)@transform(vis)
        v,_=geometry(vis.find('geometry'),src)
        mesh=v@t[:3,:3].T+t[:3,3]
        targets[m.get('name')]=((mesh.min(0)+mesh.max(0))[:2]/2).tolist()
    survey=json.loads((d/'r70.json').read_text())
    rows=[r for r in survey['candidates'] if r['status']=='PAIRED']
    comparisons=[]
    for tol in (.5,1.0):
        distances=np.array([[math.dist(np.mean(r['world_xyz'],axis=0)[:2],xy) for xy in targets.values()] for r in rows]).reshape(len(rows),len(targets))
        a,b=linear_sum_assignment(np.where(distances<=tol,distances,1000))
        pairs=[dict(ids=rows[i]['ids'],label=list(targets)[j],distance_m=float(distances[i,j])) for i,j in zip(a,b) if distances[i,j]<=tol]
        comparisons.append(dict(tolerance_m=tol,pairs=pairs,unmatched_predictions=len(rows)-len(pairs),
                                missed=[k for k in targets if not any(p['label']==k for p in pairs)]))
        print('OFFLINE_SPATIAL_MATCH',tol,'m',len(pairs),'/',len(targets),'EXTRA',len(rows)-len(pairs),flush=True)
    (d/'score.json').write_text(json.dumps(dict(scope='post-run aerial positions vs mesh box centers only',tests=comparisons),indent=2))
if __name__=='__main__':score(Path(sys.argv[1]))
