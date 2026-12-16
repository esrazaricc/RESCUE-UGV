import hashlib,sys,json,os,shutil,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
import xml.etree.ElementTree as ET
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def save(p,d):(out/p).write_text(json.dumps(d,indent=2,allow_nan=False))
out=Path(sys.argv[1])
world=Path(sys.argv[2]).resolve()
root=Path(sys.argv[3])
mission=load('board_mission.json')
items=load('board_inventory.json')['queue']
assert mission['motion_authorized'] is False
print('OFFLINE ONLY',mission['registration']['source'])
def pose(e):
    p=e.find('pose')
    if p is not None and (p.get('relative_to') or p.get('rotation_format','euler_rpy')!='euler_rpy' or p.get('degrees','false')!='false'):raise ValueError('unsupported pose')
    v=list(map(float,e.findtext('pose','0 0 0 0 0 0').split()))
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',v[3:]).as_matrix();T[:3,3]=v[:3]
    return T
def evaluate():
    import re
    targets={}
    for m in ET.parse(world).findall('./world/model'):
        name=m.get('name','')
        if not re.fullmatch(r'victim_\d+',name):continue
        if m.findtext('static','').strip().lower() not in ('true','1'):raise ValueError('nonstatic model')
        meshes=[(l,v,v.find('geometry/mesh')) for l in m.findall('link') for v in l.findall('visual') if v.find('geometry/mesh') is not None]
        if len(meshes)!=1:raise ValueError('ambiguous mesh')
        l,v,mesh=meshes[0]
        uri=mesh.findtext('uri').strip()
        if uri.startswith('model://'):p=world.parent.parent/'models'/uri[8:]
        else:p=world.parent/uri.removeprefix('file://')
        if p.suffix.lower()!='.obj' or mesh.find('submesh') is not None:raise ValueError('unsupported mesh')
        points=np.array([line.split()[1:4] for line in p.read_text(errors='replace').splitlines() if line.startswith('v ')],float)
        scale=np.fromstring(mesh.findtext('scale','1 1 1'),sep=' ')
        center=(points.min(0)+points.max(0))*scale/2
        xy=(pose(m)@pose(l)@pose(v)@np.r_[center,1])[:2]
        targets[name]=dict(xy=xy.tolist(),mesh_hash=sha(p))
    if not targets or not items:raise ValueError('no comparable targets')
    names=list(targets)
    cost=np.array([[math.dist(i['xy'],targets[n]['xy']) for n in names] for i in items])
    pairs=[]
    for i,j in zip(*linear_sum_assignment(cost)):
        cm=round(100*float(cost[i,j]),2)
        print(items[i]['id'],names[j],'XY error cm',cm)
        pairs.append(dict(id=items[i]['id'],reference=names[j],error_cm=cm))
    print('MEAN cm',round(float(np.mean([r['error_cm'] for r in pairs])),2))
    save('evaluation.json',dict(world=world.name,world_sha256=sha(world),reference_only=True,session_world_verified=False,centers=targets,pairs=pairs,candidate_count=len(items),reference_count=len(names),matching='minimum sum, no rejection gate',motion_authorized=False))
def capture():
    a=root/'air_00.npz'
    if sha(a)!=mission['inputs'][0]['sha256']:raise ValueError('air hash mismatch')
    rows=load(root/'rows.json')
    if rows[0]['stamps_ns']['depth']!=mission['registration']['aerial_stamp_ns']:raise ValueError('wrong session')
    if load(root/'streams.json')['map']!=mission['robot']:raise ValueError('wrong robot snapshot')
    for f in ['air_00.npz','rows.json','streams.json','SLAM_MAP.npz','registration.json','AERIAL_CANDIDATES_V1.json','capture.sha256']:
        if (root/f).is_file():shutil.copyfile(root/f,out/f)
    import registration_geometry_v1 as geo
    reg=geo.run(out)
    save('recomputed.json',reg)
    print('MAP REPLAY',reg['status'],reg.get('world_from_map'))
fail=False
for name,fn in [('REFERENCE',evaluate),('CAPTURE',capture)]:
    try:fn()
    except Exception as e:
        fail=True;print(name,'INCOMPLETE',repr(e))
if fail:sys.exit(2)
