"""Global known-free exploration, persistent destination and bounded transit.
Pure proposal/evidence policy. No motor or ROS API. Aerial hypotheses never authorize a path.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from rescue_mission_plan import clearance, graph
from rescue_local_policy import MapGuard
from stop_region_policy import point_report, STOP_MARGIN_M
from mission_exploration_policy import visible_frontier
from mission_progress_policy import CONTINUE, classify, vec, dxy
from mission_transit_policy import selected_state, stop_evidence, tf_only, require, same, pose_close
from mission_target_policy import migrate_blocked

MODE='GLOBAL_GRAPH_TRANSIT'
MAX_HOPS=14
MAX_SITES=64
MAX_GRAPH_MOTION=100.0


def world_xy(p,reg):
    t=reg['world_from_map']; a=math.radians(t['yaw_deg']);R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    return (R@np.asarray(p[:2],float)+np.asarray(t['xy_m'])).tolist()


def map_xy(p,reg):
    t=reg['world_from_map'];a=math.radians(t['yaw_deg']);R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    return ((np.asarray(p,float)-np.asarray(t['xy_m']))@R).tolist()


def route_standoff(path,targets):
    p=np.asarray(path,float);a=p[:-1];d=p[1:]-a
    for t in targets:
        u=np.clip(np.sum((t-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
        if np.any(np.linalg.norm(a+u[:,None]*d-t,axis=1)<1.8):return False
    return True


def graph_plans(g,res,org,rot,pose,rows,reg,state,scan_range=4.5,limit=10):
    """Use entire reachable component; each local prefix uses old exact safety gates.
    Frontier prediction is bounded 2-D visibility, not a guarantee of information gain.
    The persisted destination may be reused only after fresh connectivity calculation.
    """
    g=np.asarray(g);org=np.asarray(org,float);rot=np.asarray(rot,float);p=np.asarray(pose[:2],float)
    targets=np.asarray([r['candidate_map_xy_m'] for r in rows],float)
    require(len(rows)>0 and targets.shape==(len(rows),2) and np.isfinite(targets).all(),'INVALID_GRAPH_TARGETS')
    require(g.ndim==2 and 0<res<=.25 and g.size<=1_500_000,'INVALID_GRAPH_GRID')
    mr=min(4.5,float(scan_range));require(math.isfinite(mr) and mr>0,'INVALID_SCAN_RANGE')
    h,w=g.shape;yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),-1)+.5)*res@rot.T+org
    rr=np.linalg.norm(xy[:,:,None,:]-targets[None,None,:,:],axis=-1)
    kc=clearance(g==0,res);oc=clearance(g<=0,res)
    # Bounds at cell centres; each extracted prefix is independently checked again.
    mask=(g==0)&(kc>=.85)&(oc>=1.)&(rr.min(-1)>=1.8)
    st=tuple(np.floor((p-org)@rot/res).astype(int)[::-1]);diag={'mode':MODE,'start_cell':list(map(int,st)),'selected':0,'motion_authorized':False}
    if not(0<=st[0]<h and 0<=st[1]<w and mask[st]):return [],dict(diag,reason='START_UNSUPPORTED')
    G=graph(mask,np.ones(g.shape),res);sid=np.ravel_multi_index(st,g.shape);dd,pr=dijkstra(G,indices=sid,return_predecessors=True);dist=dd.reshape(g.shape)
    guard=MapGuard(g,res,org,math.atan2(rot[1,0],rot[0,0]))
    safe=np.isfinite(dist)&(oc>=1.3+STOP_MARGIN_M)&(kc>=math.hypot(.58,.57)+res/4+STOP_MARGIN_M)&(rr.min(-1)>=1.8+STOP_MARGIN_M)
    sites=state.get('graph_visited_sites',[]);commit=state.get('graph_commitment');history=state.get('visited_world_xy',[])
    require(len(sites)<=MAX_SITES and all(vec(x.get('world_xy'),2) for x in sites),'INVALID_SITE_MEMORY')
    require(all(vec(v,2) for v in history),'INVALID_VISIT_MEMORY')
    if float(state.get('graph_motion_m',0))>=MAX_GRAPH_MOTION:return [],dict(diag,reason='GRAPH_MOTION_BUDGET')
    cells=np.argwhere(safe&(dist>=.55));diag.update(reachable_cells=int(np.isfinite(dist).sum()),safe_sites=int(len(cells)))
    if not len(cells):return [],dict(diag,reason='NO_SAFE_SITE')
    def used(q):return any(dxy(world_xy(q,reg),s['world_xy'])<.55 for s in sites)
    dest=[]; base=visible_frontier(g,res,st,mr)
    # Do not ban intermediate travel through old locations. Only completed exploration sites
    # are retired; a changed map is re-evaluated on every planning cycle.
    def add(i,j,k,kind,gain,score,committed=False):
        q=xy[i,j]
        if used(q) or not point_report(guard,q,targets,STOP_MARGIN_M)['verified']:return
        dest.append(dict(cell=(int(i),int(j)),id=rows[k]['frame_local_id'],target_world_xy=rows[k]['world_xy_m'],site_world_xy=world_xy(q,reg),kind=kind,gain=int(gain),score=float(score),committed=committed,site_range_m=float(rr[i,j,k]),site_cost_m=float(dist[i,j])))
    # Continue the same selected global destination rather than oscillating between local frontiers.
    if commit and int(commit.get('hops',MAX_HOPS))<MAX_HOPS and vec(commit.get('site_world_xy'),2):
        q=np.asarray(map_xy(commit['site_world_xy'],reg));kmatch=[k for k,r in enumerate(rows) if same(r['world_xy_m'],commit.get('target_world_xy'))]
        if len(kmatch)==1:
            order=np.argsort(np.linalg.norm(xy[cells[:,0],cells[:,1]]-q,axis=1))[:12]
            for n in order:
                i,j=cells[n]
                if dxy(xy[i,j],q)>.40:break
                add(i,j,kmatch[0],commit.get('kind','FRONTIER'),0,1e6,True)
                if dest:break
    # All target hypotheses, including those without a complete aerial guide.
    # Choose known-space approach sites only if they improve the best previously achieved range.
    for k,r in enumerate(rows):
        t=targets[k];tw=r['world_xy_m'];best=min([dxy(p,t)]+[dxy(v,tw) for v in history]);idx=np.lexsort((dist[cells[:,0],cells[:,1]],rr[cells[:,0],cells[:,1],k]))
        chosen=0
        for n in idx:
            i,j=cells[n];rng=float(rr[i,j,k]);improve=best-rng
            if improve<.35:break
            if chosen>=4:break
            if any(dxy(xy[i,j],xy[x['cell']])<.6 and x['id']==r['frame_local_id'] for x in dest):continue
            before=len(dest);add(i,j,k,'KNOWN_TARGET_APPROACH',0,8.+2*improve/(1+float(dist[i,j]))+(5. if rng<=2.3 else 0.));chosen+=len(dest)>before
    # Search frontiers across the entire component, not only within a 5.5m movement radius.
    unknown=(g==-1);near_unknown=distance_transform_edt(~unknown)*res if unknown.any() else np.full(g.shape,np.inf)
    stride=max(1,round(.32/res));samples=cells[(cells[:,0]%stride==0)&(cells[:,1]%stride==0)&(near_unknown[cells[:,0],cells[:,1]]<=mr+res)]
    # Bound computation deterministically; keep coverage across the component.
    if len(samples)>3000:samples=samples[np.linspace(0,len(samples)-1,3000).astype(int)]
    count=0
    for i,j in samples:
        q=xy[i,j]
        if used(q):continue
        new=visible_frontier(g,res,(i,j),mr)-base
        if len(new)<5:continue
        count+=1;k=int(np.argmin(rr[i,j]));score=math.log1p(len(new))*3/(1+.12*float(dist[i,j]))+1/(1+float(rr[i,j,k]))
        add(i,j,k,'FRONTIER',len(new),score)
    diag.update(frontier_samples=int(len(samples)),positive_frontiers=count,destination_count=len(dest),nearest_safe_site_m={r['frame_local_id']:float(rr[:,:,k][safe].min()) for k,r in enumerate(rows)},current_visible_unknown=len(base))
    selected=[];seen=[]
    for d in sorted(dest,key=lambda z:-z['score']):
        if any(dxy(d['site_world_xy'],v)<.55 for v in seen):continue
        seen.append(d['site_world_xy']);end=np.ravel_multi_index(d['cell'],g.shape)
        chain=[int(end)]
        while chain[-1]!=sid and len(chain)<=g.size:
            n=int(pr[chain[-1]])
            if n<0:break
            chain.append(n)
        if chain[-1]!=sid:continue
        chain=chain[::-1];goals=[]
        # Prefer short 3.2m execution horizons; allow original 5.5m staging limit if
        # needed to reach the next safe stop. Final actual Nav2 path remains <=6m.
        indices=[l for l in range(1,len(chain)) if .55<=dd[chain[l]]<=5.5 and safe[np.unravel_index(chain[l],g.shape)]]
        indices.sort(key=lambda l:(dd[chain[l]]>3.2, -dd[chain[l]] if dd[chain[l]]<=3.2 else dd[chain[l]]))
        for l in indices:
            i,j=np.unravel_index(chain[l],g.shape);q=xy[i,j]
            if any(dxy(q,[v['x'],v['y']])<.45 for v in goals):continue
            pts=[p.tolist()]+[xy[np.unravel_index(n,g.shape)].tolist() for n in chain[:l+1]]
            if not point_report(guard,q,targets,STOP_MARGIN_M)['verified'] or not guard.check(pts) or not route_standoff(pts,targets):continue
            delta=q-xy[np.unravel_index(chain[max(0,l-3)],g.shape)]
            if np.linalg.norm(delta)<.05:continue
            goals.append(dict(x=float(q[0]),y=float(q[1]),yaw=float(math.atan2(delta[1],delta[0])),score=d['score'],strict_known_route=True,max_route_length_m=6.,clearance_threshold_m=1.,backtrack=False,selection_mode=MODE,site_world_xy=d['site_world_xy'],site_kind=d['kind'],global_site_cost_m=d['site_cost_m'],known_path_length_m=float(dd[chain[l]]),predicted_new_frontier_cells=d['gain'],site_target_range_m=d['site_range_m'],offline_prefix_verified=True))
            if len(goals)>=4:break
        if goals:
            selected.append(dict(id=d['id'],goals=goals,hypothesis_length_m=None,guide_mode=MODE))
            if len(selected)>=limit:break
    diag.update(selected=len(selected),reason='OK' if selected else 'NO_REACHABLE_GLOBAL_VIEWPOINT');return selected,diag


def graph_selected(state,r):
    c=r['goal'];site=c['site_world_xy'];target=r['target_world_xy'];require(vec(site,2) and vec(target,2),'INVALID_GRAPH_DESTINATION')
    old=state.get('graph_commitment') or {};hops=int(old.get('hops',0)) if same(old.get('target_world_xy'),target) and vec(old.get('site_world_xy'),2) and dxy(site,old['site_world_xy'])<=.55 else 0
    require(hops<MAX_HOPS,'GLOBAL_SITE_HOP_BUDGET')
    return dict(state,graph_commitment=dict(site_world_xy=site,target_world_xy=target,kind=c['site_kind'],hops=hops+1))


def graph_progress(r,state,clock):
    require(r.get('guide_mode')==MODE and stop_evidence(r),'GLOBAL_GRAPH_STOP_UNVERIFIED')
    require(classify(r,r.get('cancel_reason'),True) in CONTINUE and r.get('action_error_code')==0 and (r.get('cancel_reason') is None or tf_only(r)),'GLOBAL_GRAPH_ACTION_UNVERIFIED')
    p,e,t=(r[k] for k in ('start_world_xy','final_world_xy','target_world_xy'));require(all(vec(v,2) for v in (p,e,t)),'GLOBAL_GRAPH_POSE_INVALID')
    out=selected_state(state,t,p);h=out.get('visited_world_xy',[]);epoch=out['epoch_visited_world_xy'];require((not h or dxy(h[-1],p)<=.60) and dxy(epoch[-1],p)<=.60,'GLOBAL_GRAPH_HISTORY_DISCONTINUITY')
    # Project onto the exact checked polyline, not straight-line victim distance.
    pts=np.asarray(r.get('checked_path_xy'),float);require(pts.ndim==2 and pts.shape[1]==2 and len(pts)>=2 and np.isfinite(pts).all(),'GLOBAL_GRAPH_PATH_EVIDENCE_MISSING')
    lengths=np.linalg.norm(np.diff(pts,axis=0),axis=1);arc=np.r_[0.,np.cumsum(lengths)];segments=np.diff(pts,axis=0)
    def along(p):
        q=np.asarray(p[:2]);u=np.clip(np.sum((q-pts[:-1])*segments,axis=1)/np.maximum(lengths**2,1e-12),0,1);dev=np.linalg.norm(pts[:-1]+u[:,None]*segments-q,axis=1)
        # Conservative earliest projection when closest segments are ambiguous.
        inds=np.where(dev<=dev.min()+.025)[0];return float(np.min(arc[inds]+u[inds]*lengths[inds]))
    require(along(r['final_pose'])-along(r['start_pose'])>=.20,'GLOBAL_GRAPH_NO_LOCAL_PROGRESS')
    motion=float(out.get('graph_motion_m',0))+float(r['odometry_travel_m']);require(motion<=MAX_GRAPH_MOTION+6.5,'GLOBAL_GRAPH_TRAVEL_BUDGET')
    cm=out.get('graph_commitment');require(cm and vec(cm.get('site_world_xy'),2),'GLOBAL_GRAPH_COMMITMENT_MISSING')
    sites=list(out.get('graph_visited_sites',[]));edges=list(out.get('graph_edges',[]))
    edges.append(dict(start_world_xy=p,end_world_xy=e,target_world_xy=t,travel_m=r['odometry_travel_m'],clock_ns=clock,kind='OBSERVED_TRANSIT_NOT_REUSABLE_AUTHORIZATION'))
    if dxy(e,cm['site_world_xy'])<=.40 or cm['hops']>=MAX_HOPS:
        require(len(sites)<MAX_SITES,'GLOBAL_SITE_MEMORY_BUDGET');sites.append(dict(world_xy=cm['site_world_xy'],target_world_xy=t,reason='REACHED' if dxy(e,cm['site_world_xy'])<=.40 else 'HOP_LIMIT'));cm=None
    return dict(out,anchor_world_xy=t,visited_world_xy=(h or [p])+[e],epoch_visited_world_xy=epoch+[e],deferred_world_xy=r.get('deferred_world_xy',[]),rotation_replans=0,graph_motion_m=motion,graph_edges=edges,graph_visited_sites=sites,graph_commitment=cm,resume_guard={'pose':r['final_pose'],'odom':r['final_odom_pose'],'clock_ns':clock})


def migrate_a7(m,state,meta):
    require(m.get('architecture')=='persistent_runtime_A7','NOT_A7_MISSION')
    q=migrate_blocked(m,state,meta)
    require(vec(state.get('epoch_target_world_xy'),2) and same(state['epoch_target_world_xy'],q['anchor_world_xy']) and state.get('epoch_visited_world_xy') and all(vec(v,2) for v in state['epoch_visited_world_xy']),'A7_EPOCH_EVIDENCE_MISSING')
    return dict(state,**dict(q,graph_commitment=None,graph_visited_sites=[],graph_edges=[],graph_motion_m=0.,migration='A7_GLOBAL_GRAPH_RESUME'))
