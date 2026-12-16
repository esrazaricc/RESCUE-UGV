import hashlib
import numpy as np

def center(model,world,T):
    entries=[(l,v) for l in model.findall('link') for v in l.findall('visual') if v.find('geometry/mesh') is not None]
    if len(entries)!=1:raise ValueError('Expected one OBJ visual per victim: '+model.get('name'))
    l,v=entries[0]
    mesh=v.find('geometry/mesh')
    uri=mesh.findtext('uri').strip()
    p=world.parent.parent/'models'/uri[8:] if uri.startswith('model://') else world.parent/uri.removeprefix('file://')
    if p.suffix.lower()!='.obj' or mesh.find('submesh') is not None:raise ValueError('Unsupported victim mesh')
    data=p.read_bytes()
    pts=np.array([q[1:4] for q in map(bytes.split,data.splitlines()) if q and q[0]==b'v'],float)
    scale=np.array(mesh.findtext('scale','1 1 1').split(),float)
    if pts.ndim!=2 or pts.shape[1]!=3 or scale.shape!=(3,) or not np.isfinite(pts).all() or not np.isfinite(scale).all():raise ValueError('Invalid OBJ')
    mid=(pts.min(0)+pts.max(0))*.5*scale
    xyz=(T(model)@T(l)@T(v)@np.r_[mid,1])[:3]
    origin=T(model)[:2,3]
    return dict(model=model.get('name'),center_world=xyz[:2].tolist(),origin_world=origin.tolist(),delta_m=float(np.linalg.norm(xyz[:2]-origin)),mesh_sha256=hashlib.sha256(data).hexdigest())
