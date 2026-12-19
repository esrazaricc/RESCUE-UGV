"""Read-only static scene alignment, same SDF simulation only."""
import sys,json,zipfile,io,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
B=Path(__file__).resolve().parent
def centers(a):
    return np.argwhere(a)[:,::-1]*.1-15.95
def cloud(row,im):
    for k,x in im.items():
        if hashlib.sha256(x.tobytes()).hexdigest()!=row['images'][k]['sha256']:raise ValueError(k)
    z=im['depth'];t=im['thermal']
    if not np.allclose(row['pose']['rpy'],[0,np.pi/2,0]) or z.shape!=(640,640):raise ValueError('camera')
    x,y,h=row['pose']['xyz']
    v,u=np.where((z<h-.35)&(z>h-6)&~((t>=29829)&(t<=31225)))
    p=np.c_[x+(319.5-v)*z[v,u]/554.2562584,y+(319.5-u)*z[v,u]/554.2562584]
    return centers(raster(p[np.abs(p).max(1)<14.5]))
def raster(p):
    out=np.zeros((320,320),bool)
    i,j=np.floor((p+16)*10).astype(int).T
    m=(i>=0)&(j>=0)&(i<320)&(j<320)
    out[j[m],i[m]]=True
    return out
def rotate(p,a):
    c,s=np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))
    return p@np.array([[c,s],[-s,c]])
def search(grid,p):
    trials=[]
    for a in range(-180,180,2):
        mask=raster(rotate(p,a))
        overlap=fftconvolve(grid.astype(float),mask[::-1,::-1].astype(float),mode='full')[304:335,304:335]
        j,i=np.unravel_index(overlap.argmax(),overlap.shape)
        score=overlap[j,i]/(grid.sum()+len(p)-overlap[j,i])
        trials.append((float(score),a,[float(i-15)/10,float(j-15)/10]))
    return sorted(trials,reverse=True)
def main(src):
    grid=np.asarray(Image.open(B/'enkaz.pgm'))[::-1]==0
    grid=grid.reshape(320,2,320,2).any(axis=(1,3))
    grid[:15]=grid[-15:]=False;grid[:,:15]=grid[:,-15:]=False
    with zipfile.ZipFile(src) as raw,zipfile.ZipFile(io.BytesIO(raw.read('views.zip'))) as z:
        rows=json.loads(z.read('index.json'))['views']
        p,q=[cloud(r,dict(np.load(io.BytesIO(z.read(f'view_{i}.npz'))))) for i,r in enumerate(rows)]
    trials=search(grid,p);score,a,xy=trials[0]
    q=rotate(q,a)+xy;ref=centers(grid)
    def m(u,v):
        d=cKDTree(u).query(v)[0]
        return dict(p90_m=float(np.percentile(d,90)),within_025=float((d<=.25).mean()))
    result=dict(source=Path(src).name,registration_validated=False,motion_authorized=False,used_gazebo_reference=False,
      method='view 0 fit, view 1 check, yaw step 2 deg, translation +/-1.5 m step 0.10 m, nominal SDF cameras',
      map_from_world_candidate=dict(yaw_deg=a,xy_m=xy,iou=score),next_yaw_trial=trials[1],
      heldout_depth_to_map=m(ref,q),heldout_map_to_depth=m(q,ref))
    print(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    out=main(sys.argv[1])
    Path(Path(sys.argv[1]).stem+'_alignment.json').write_text(json.dumps(out,indent=2))
