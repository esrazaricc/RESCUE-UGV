"""Offline heading-lattice feasibility. NO ROS / actuation. Aerial unknown is not free."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation
from rescue_mission_plan import clearance
from rescue_global_exploration import build, STEP
MOVES=((0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1))

def kernel(hx,hy,i,step,length=0):
    # Conservative grid intersection of a swept rectangle and cell squares.
    th=i*math.pi/4;c,s=math.cos(th),math.sin(th)
    n=math.ceil((math.hypot(hx+length,hy)+step)/step)
    y,x=np.mgrid[-n:n+1,-n:n+1]*step
    u=x*c+y*s;v=-x*s+y*c;pad=step/2*(abs(c)+abs(s))
    return (u>=-hx-pad)&(u<=hx+length+pad)&(abs(v)<=hy+pad)

def lattice(free,hx,hy,step,start,yaw,allowed=None,weight=None,return_graph=False, *, reverse_penalty=None, require_start_turn=True):
    h,w=free.shape;N=h*w;ids=np.arange(N,dtype=np.int32).reshape(h,w)
    if allowed is None:allowed=np.ones_like(free)
    if weight is None:weight=np.ones(free.shape)
    valid=np.stack([binary_erosion(free,kernel(hx,hy,i,step),border_value=0)&allowed for i in range(8)])
    # Turning requires the whole circumscribed disk to fit; conservative for any angle.
    turn=clearance(free,step)>=math.hypot(hx,hy)
    hd=round(yaw/(math.pi/4))%8
    if not (0<=start[0]<h and 0<=start[1]<w and (turn[start] or not require_start_turn) and valid[hd][start]):return None
    A=[];B=[];C=[]
    for i,(dy,dx) in enumerate(MOVES):
        length=step*math.hypot(dx,dy)
        swept=binary_erosion(free,kernel(hx,hy,i,step,length),border_value=0)
        iy,ix=np.where(valid[i]&swept);jy=iy+dy;jx=ix+dx
        ok=(jy>=0)&(jy<h)&(jx>=0)&(jx<w);iy,ix,jy,jx=[v[ok] for v in (iy,ix,jy,jx)];ok=valid[i,jy,jx];iy,ix,jy,jx=[v[ok] for v in (iy,ix,jy,jx)]
        A.append(ids[iy,ix]+i*N);B.append(ids[jy,jx]+i*N);C.append(length*(weight[iy,ix]+weight[jy,jx])/2)
        if reverse_penalty is not None:
            reverse_cost = C[-1] * reverse_penalty
            A.append(ids[jy, jx] + i * N)
            B.append(ids[iy, ix] + i * N)
            C.append(reverse_cost)
        for j in ((i+1)%8,(i-1)%8):
            iy,ix=np.where(valid[i]&valid[j]&turn);a=ids[iy,ix];A.append(a+i*N);B.append(a+j*N);C.append(.20*weight[iy,ix])
    G=coo_matrix((np.concatenate(C),(np.concatenate(A),np.concatenate(B))),shape=(8*N,8*N)).tocsr()
    src=int(ids[start]+hd*N);d,pr=dijkstra(G,indices=src,return_predecessors=True)
    return (d.reshape(8,h,w),pr,src,G) if return_graph else (d.reshape(8,h,w),pr,src)

def audit(snapshot):
    cap=snapshot/'capture'; reg=json.loads((snapshot/'REGISTRATION_GEOMETRY_V1_REPORT.json').read_text());m=build(cap,reg)
    meta=json.loads((cap/'MAP_REPORT.json').read_text());pose=np.array(meta['map_chassis_xyz'][:2]);yaw=Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2]
    check=json.loads((snapshot/'SNAPSHOT_CHECK.json').read_text()); assert check['map_unchanged'] and check['clock_brackets_aerial'] and check['pose_endpoint_delta_m']<.05 and check['pose_endpoint_delta_deg']<2
    targets=json.loads((snapshot/'AERIAL_MAP_PREVIEW.json').read_text())['candidates'];q=m['q'];start=tuple(np.rint((pose-m['lo'])/STEP).astype(int)[::-1]);h,w=m['vals'].shape;N=h*w
    ranges=[np.linalg.norm(q-np.array(t['candidate_map_xy_m']),axis=2) for t in targets]
    # Exclude proximity to all target hypotheses, with half-cell allowance.
    allowed=np.logical_and.reduce([r>=1.8 for r in ranges]);out=[]
    for mode,free in [('AERIAL_FLOOR_OR_SLAM',m['free']&(m['hard_clear']>0)),('OCCLUDED_HYPOTHESIS',m['hard_clear']>0),('SLAM_KNOWN_ONLY',m['vals']==0)]:
        stop_cl=clearance(free,STEP)
        for profile,hx,hy in [('CURRENT_PADDED_NAV2',.58,.57),('PHYSICAL_ONLY_DIAGNOSTIC',.32,.30)]:
            r=lattice(free,hx,hy,STEP,start,yaw,allowed,m['risk'] if mode!='SLAM_KNOWN_ONLY' else None)
            record={'mode':mode,'profile':profile,'half_extents_m':[hx,hy],'start_supported':r is not None,'targets':[]}
            if r is not None:
                d,pr,src=r;reachable=np.isfinite(d);record['reachable_area_m2']=float(reachable.any(axis=0).sum()*STEP**2)
                for target,rr in zip(targets,ranges):
                    stops=reachable&(stop_cl[None]>=1.30);ends=stops&(rr[None]<=2.)
                    # Separate geometry-only near test from unchanged 1.30m stopping rule.
                    near=reachable&(rr[None]<=2.)
                    x={'id':target['frame_local_id'],'xy_m':target['candidate_map_xy_m'],'near_with_stop_rule':bool(ends.any()),'near_without_stop_rule_diagnostic':bool(near.any()),'nearest_stop_m':float(np.broadcast_to(rr,d.shape)[stops].min()) if stops.any() else None,'closest_reachable_center_m':float(np.broadcast_to(rr,d.shape)[reachable].min()),'path_xy_heading':[]}
                    if ends.any():
                        ix=int(np.argmin(np.where(ends,d,np.inf)));states=[ix]
                        while ix!=src:
                            ix=int(pr[ix]);assert ix>=0;states.append(ix)
                        states=np.array(states[::-1]);cell=states%N;xy=q[cell//w,cell%w];x['path_xy_heading']=np.c_[xy,(states//N)*45].tolist();x['path_length_m']=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum());x['unknown_center_fraction']=float(np.mean(m['vals'][cell//w,cell%w]==-1))
                    record['targets'].append(x)
            out.append(record);print(mode,profile,[(t['id'],t['near_with_stop_rule'],round(t['nearest_stop_m'],2) if t['nearest_stop_m'] is not None else None,t['near_without_stop_rule_diagnostic']) for t in record['targets']],flush=True)
    return {'status':'OFFLINE_HEADING_AUDIT','source':snapshot.name,'pose_xy_m':pose.tolist(),'resolution_m':STEP,'goal_range_m':[1.8,2.0],'stop_clearance_m':1.30,'motion_authorized':False,'registration_validated':False,'ground_truth_used':False,'results':out,'limitations':['Eight headings, forward only, conservative full-disk turns; grid approximation can reject feasible routes','Aerial flat floor and height assumptions, provisional registration; occluded hypothesis may cross real obstacles','Regridded SLAM centers are not an executable known-free footprint proof','Physical-only profile removes safety margin for diagnosis only; no parameter change','No live Nav2 validation, motion or victim identity confirmation; target exclusion center-based']}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.write_text(json.dumps(audit(a.snapshot),indent=2,allow_nan=False)+'\n')
