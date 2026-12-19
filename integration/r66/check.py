"""R61. Retrospective evidence checks for the fixed R49 simulation only."""
import sys,math,io,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from PIL import Image
import registration as reg
B=Path(__file__).resolve().parent
def require(ok,why):
    if not ok:raise ValueError(why)
def fraction(a,b):
    return float((cKDTree(a).query(b)[0]<=.25).mean())
def heldout(a,b):
    return min(fraction(a,b),fraction(b,a))
def lidar_score(tree,p):
    e=tree.query(p)[0]
    med,p90=map(float,np.percentile(e,[50,90]))
    return dict(median=med,p90=p90,passed=med<=.15 and p90<=.35)
def check(src):
    path=B/'enkaz.pgm'
    require(hashlib.sha256(path.read_bytes()).hexdigest()=='47a578e82b66dd16e4759acd721783066ccd95d293fe131500213c9bb9c21fb7','MAP')
    with zipfile.ZipFile(src) as z:
        d=json.loads(z.read('localization.json'))
        meta=json.loads(z.read('result.json'))
        require(meta['simulation_only'] is True and meta['physical_motion_authorized'] is False and d['stop_confirmed'] and d['status']=='SIM_POSE_REACHED_BURST','RUN')
        with zipfile.ZipFile(io.BytesIO(z.read('views.zip'))) as v:
            rows=json.loads(v.read('index.json'))['views']
            require(len(rows)==2 and 0<rows[1]['stamp_ns']-rows[0]['stamp_ns']<=2e9,'PAIR')
            require(all(np.allclose(r['pose']['xyz'],[i*2,0,30]) for i,r in enumerate(rows)),'CAMERA')
            clouds=[reg.cloud(r,dict(np.load(io.BytesIO(v.read(f'view_{i}.npz'))))) for i,r in enumerate(rows)]
    raw=np.asarray(Image.open(path))[::-1]==0
    grid=raw.reshape(320,2,320,2).any(axis=(1,3))
    grid[:15]=grid[-15:]=False;grid[:,:15]=grid[:,-15:]=False
    ref=reg.centers(grid)
    tests={};details=[]
    for i,p in enumerate(clouds):
        require(len(p)>1000,'DEPTH')
        trials=reg.search(grid,p)
        score,angle,xy=trials[0]
        gap=score-trials[1][0]
        q=clouds[1-i]
        f=heldout(ref,q)
        tests[f'view_{i}']=angle==0 and xy==[0,0] and score>=.70 and gap>=.05 and f>=.90
        details.append(dict(iou=score,yaw=angle,xy=xy,other_yaw_gap=gap,heldout_min_fraction=f))
    tests['reject_shifted_map']=heldout(ref+[1.,0],clouds[1])<.9
    tests['reject_rotated_map']=heldout(reg.rotate(ref,10),clouds[1])<.9
    section=B/'section.pgm'
    require(hashlib.sha256(section.read_bytes()).hexdigest()=='52b9382abe980758715963fc5af6823f717fbd6790949a050821d974b93baf04','SECTION')
    silhouette=np.asarray(Image.open(section))[::-1]==0
    tree=cKDTree(np.argwhere(silhouette)[:,::-1]*.05-15.975)
    frames=d['frames'];ts=np.array([r['stamp_ns'] for r in frames])
    require(len(ts)>2 and np.all(np.diff(ts)>0) and ts[0]>rows[1]['stamp_ns'] and ts[-1]<=d['final_odometry']['t'],'TIME')
    scans=[];stamp=[]
    for s in d['scan_audit']:
        if not ts[0]<=s['t']<=ts[-1]:continue
        x,y,h=s['map_pose'];r=np.array(s['ranges'],float)
        good=np.isfinite(r)&(r>=.12)&(r<=45)
        require(len(r)==1440 and good.sum()>720,'SCAN')
        a=h+d['angle_min']+np.arange(len(r))*d['angle_increment']
        scans.append(np.c_[x+r*np.cos(a),y+r*np.sin(a)][good]);stamp.append(s['t'])
    require(len(scans)>=10 and np.all(np.diff(stamp)>0),'SCAN_COUNT')
    tests['scan_time']=max(min(abs(t-ts)) for t in stamp)<=.25e9 and max(min(abs(t-np.array(stamp))) for t in ts)<=1e9
    positions=np.array([r['map_pose'] for r in frames])
    residuals=[]
    for s in d['scan_audit']:
        if s['t'] in stamp:
            delta=positions[np.argmin(abs(ts-s['t']))]-s['map_pose']
            residuals.append([math.hypot(*delta[:2]),abs(math.remainder(delta[2],math.tau))])
    tests['frame_pose']=bool(np.all(np.isfinite(positions)) and np.all(np.array(residuals)<[.15,.15]))
    tests['amcl']=len(d['checks'])>=3 and all(r['ok'] for r in d['checks'][-3:]) and len(d['amcl_history'])>0 and all(len(r['variance'])==3 and all(0<=v<.05 for v in r['variance']) for r in d['amcl_history'])
    halves=[lidar_score(tree,np.vstack([scans[i] for i in group])) for group in np.array_split(np.arange(len(scans)),2)]
    tests['scan_halves']=all(h['passed'] for h in halves)
    tests['reject_shifted_scan']=not lidar_score(tree,np.vstack(scans)+[1,0])['passed']
    tests['reject_rotated_scan']=not lidar_score(tree,reg.rotate(np.vstack(scans),10))['passed']
    return dict(source=Path(src.name).name if hasattr(src,"read") else Path(src).name,simulation_consistency=all(tests.values()),registration_validated=False,motion_authorized=False,checks={k:bool(v) for k,v in tests.items()},views=details,scan_count=len(scans),scan_halves=halves)
if __name__=='__main__':
    result=check(sys.argv[1])
    print(json.dumps(result,indent=2))
    Path(Path(sys.argv[1]).stem+'_R61.json').write_text(json.dumps(result,indent=2))
    if not result['simulation_consistency']:sys.exit('HOLD')
