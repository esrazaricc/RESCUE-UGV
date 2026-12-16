import json,sys,hashlib,math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from center import center
def T(e):
    p=e.find('pose')
    if p is not None and (p.get('relative_to') or p.get('degrees','false')!='false' or p.get('rotation_format','euler_rpy')!='euler_rpy'):raise ValueError('Unsupported pose')
    v=list(map(float,e.findtext('pose','0 0 0 0 0 0').split()))
    m=np.eye(4);m[:3,3]=v[:3];m[:3,:3]=Rotation.from_euler('xyz',v[3:]).as_matrix()
    return m
d=Path(sys.argv[1])
inv=json.loads((d/'inventory.json').read_text())
assert inv['frame']=='world' and inv['motion_authorized'] is False
if inv['source']=='R96_REPLAY':
    ref=json.loads(Path('reference.json').read_text())
    targets={n:v['xy'] for n,v in ref['centers'].items()}
    sha=ref['world_sha256']
else:
    world=Path.home()/'rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf'
    sha=hashlib.sha256(world.read_bytes()).hexdigest()
    targets={m.get('name'):center(m,world,T)['center_world'] for m in ET.parse(world).findall('./world/model') if m.get('name','').startswith('victim_')}
if not targets:raise ValueError('NO_REFERENCE')
q=inv['queue']
D=np.array([[math.dist(a['xy'],b) for b in targets.values()] for a in q]).reshape(len(q),len(targets))
ii,jj=linear_sum_assignment(np.where(D<=.60,D,1e6))
pairs=[dict(candidate=q[i]['id'],reference=list(targets)[j],error_cm=round(100*D[i,j],2)) for i,j in zip(ii,jj) if D[i,j]<=.60]
record=dict(source=inv['source'],world_sha256=sha,session_world_verified=False,motion_authorized=False,pairs=pairs,matched=len(pairs),unmatched_candidates=len(q)-len(pairs),unmatched_references=len(targets)-len(pairs),offline_gate_m=.60)
(d/'comparison.json').write_text(json.dumps(record,indent=2))
print('OFFLINE_REFERENCE_ONLY',len(pairs),'/',len(targets),'SESSION_WORLD_UNVERIFIED',pairs)
