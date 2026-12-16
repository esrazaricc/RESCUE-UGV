"""Simulation mission queue. A candidate cannot become a completed visit by detection alone."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment

def provisional(queue,reg,meta):
    if reg.get('status')!='GEOMETRY_CANDIDATE' or reg.get('ground_truth_used') is not False:return []
    v=reg['world_from_map']
    yaw=math.radians(v['yaw_deg'])
    out=[]
    for t in queue:
        x,y=np.subtract(t['xy'],v['xy_m'])
        xy=[float(math.cos(yaw)*x+math.sin(yaw)*y),float(-math.sin(yaw)*x+math.cos(yaw)*y)]
        out.append(dict(id=t['id'],hint_map=xy,radius=t['radius95_max_m'],views=t['views'],state='NEEDS_GROUND_VIEW',arrival_verified=False))
    return out

def order(rows,pose):
    todo=[r for r in rows if not r['arrival_verified'] and r['state']!='REJECTED']
    p=pose[:2];result=[]
    while todo:
        best=min(todo,key=lambda t:(math.dist(p,t['hint_map'])+t['radius'],t['id']))
        result.append(best['id']);todo.remove(best);p=best['hint_map']
    return result

def observation_ring(rows,grid,res,origin,quat):
    from scipy.ndimage import distance_transform_edt
    rot=Rotation.from_quat(quat).as_matrix()[:2,:2]
    obs=distance_transform_edt(np.pad(grid<=0,1,constant_values=False))[1:-1,1:-1]*res
    known=distance_transform_edt(np.pad(grid==0,1,constant_values=False))[1:-1,1:-1]*res
    def cell(p):
        x,y=np.floor((np.array(p)-origin[:2])@rot/res).astype(int)
        return y,x
    def inside(y,x):return 0<=y<grid.shape[0] and 0<=x<grid.shape[1]
    for row in rows:
        p=row['hint_map'];opts=[]
        for a in np.arange(72)*math.pi/36:
            q=np.array(p)-2.20*np.array([math.cos(a),math.sin(a)])
            y,x=cell(q)
            if not inside(y,x) or grid[y,x]!=0:continue
            margin=.25+math.sqrt(2)*res
            if obs[y,x]<1.3+margin or known[y,x]<math.hypot(.58,.57)+res/4+margin:continue
            if any(math.dist(q,t['hint_map'])<2.05 for t in rows):continue
            cells=[cell(v) for v in np.linspace(q,p,1+math.ceil(2.2/res*2))[:-3]]
            if any(not inside(i,j) or grid[i,j]!=0 for i,j in cells):continue
            opts.append([float(q[0]),float(q[1]),float(math.remainder(a,math.tau))])
        row['geometric_views_only']=opts
        row['needs_exploration']=not bool(opts)
        row['motion_authorized']=False
        row['needs_relocalization']=True

def associate(rows,ground):
    if not rows or not ground:return []
    d=np.array([[math.dist(t['hint_map'],g['xy']) for g in ground] for t in rows])
    ok=np.array([[d[i,j]<=min(2.,t['radius']+g['radius']) for j,g in enumerate(ground)] for i,t in enumerate(rows)])
    ii,jj=linear_sum_assignment(np.where(ok,d,1e6))
    return [dict(air=rows[i]['id'],ground=ground[j]['id'],gap_m=float(d[i,j]),ambiguous=bool(ok[i].sum()>1 or ok[:,j].sum()>1),identity_confirmed=False) for i,j in zip(ii,jj) if ok[i,j]]

def update(row,evidence):
    if row['arrival_verified']:return False
    if not (evidence.get('id')==row['id'] and all(evidence.get(k) is True for k in
        ('identity_confirmed','registration_validated','final_idle_verified','arrival_verified','fresh_unique_multimodal'))):return False
    if not 1.8<=evidence.get('distance_m',float('inf'))<=2.:return False
    row.update(state='VISITED',arrival_verified=True)
    return True

def next_phase(rows,frontiers,unseen):
    if any(not t['arrival_verified'] and t['state'] not in ('REJECTED','DEFERRED') for t in rows):return 'VERIFY'
    if frontiers:return 'EXPLORE'
    if unseen or any(t['state']=='DEFERRED' for t in rows):return 'INCOMPLETE'
    return 'COVERAGE_REVIEW'

def history(folder,base,m):
    import json
    def read(f):return json.loads(f.read_text())
    log=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines() if s.strip()]
    start=[e for e in log if e['status']=='start'][-1]
    task=start['task']
    if read(base/'stop_interlock.json')['task_id']!=task:return []
    d=read(base/(task+'.json'))
    if (d['task_id']!=task or d['status']!='STOPPED_ALTERNATIVE_PLANNED' or not d['final_idle_verified']
        or not d['terminal_stop']['verified'] or d['motion_authorized'] or d['interruption']!='SUPERVISOR_CANCEL'
        or m['receipt_clock_ns']<d['arrival_clock_ns'] or math.dist(d['final_pose'][:2],m['map_chassis_xyz'][:2])>.1):return []
    yaw=Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2]
    if abs(math.remainder(yaw-d['final_pose'][2],math.tau))>math.radians(5):return []
    tracks={}
    for e in log:
        if e['status']=='VERIFY' and start['stamp_ns']<=e['stamp_ns']<=d['arrival_clock_ns']:
            for ob in e['observations']:
                p=ob.get('map')
                if p and p['frame_id']=='map' and p['measured_this_frame']:
                    tracks.setdefault(ob['id'],{})[e['stamp_ns']]=p
    out=[]
    for k,t in tracks.items():
        if len(t)<2:continue
        pt=np.median([v['xyz_m'][:2] for v in t.values()],axis=0)
        if max(math.dist(pt,v['xyz_m'][:2]) for v in t.values())<.35:
            out.append(dict(id=task+'_'+k,xy=pt.tolist(),radius=max(v['horizontal_95_radius_m'] for v in t.values()),
                            historical_only=True,reliable=False,age_s=(m['receipt_clock_ns']-max(t))/1e9))
    return out
