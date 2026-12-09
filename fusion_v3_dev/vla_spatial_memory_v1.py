#!/usr/bin/env python3
"""Read-only stationary spatial candidate tokens. No ROS, motor or target authorization.
Requires vla_dataset_v1.py. Uses only observations at/before each joined timestamp.
"""
import argparse, json, math, statistics, time
from pathlib import Path
import torch
from torch import nn
from vla_dataset_v1 import Capture

MAX_TARGETS=16
FEATURES=('air_present','ground_present','air_map_present','ground_map_present',
          'air_x','air_y','ground_x','ground_y','ground_z','air_extent_x','air_extent_y','air_extent_z',
          'air_warm_fraction','air_valid_fraction','air_rgb_observed','air_rgb_supported','air_rgb_conf','air_rgb_iou',
          'ground_rgb_conf','ground_warm_fraction','ground_valid_fraction','ground_local_continuity',
          'ground_depth','ground_age','air_ground_separation','association_ambiguous','association_provisional')
GATE_M=1.0

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)

def vec(v,n):
    require(isinstance(v,list) and len(v)==n and all(math.isfinite(float(x)) for x in v),'Invalid coordinate')
    return [float(x) for x in v]

def bounded(x,lo=0.,hi=1.):
    x=float(x); require(math.isfinite(x) and lo<=x<=hi,'Invalid bounded feature');return x

def replay_index(path,cap):
    if path is None:return {}
    r=json.loads(Path(path).read_text());require(r['status']=='ARZU_FUSION_REPLAY_COMPLETE' and r['motion_authorized'] is False,'Unexpected replay status')
    require(r['source_sha256']==cap.report['source_sha256'],'Replay source mismatch')
    require(r['matched_rows']==len(cap.rows) and r['unique_visual_inputs']==len(r['samples']),'Replay row count')
    rows={(x['aerial_stamp_ns'],x['aerial_file'],x['ground_file']):x for x in cap.rows}; out={}
    for x in r['samples']:
        k=(x['aerial_stamp_ns'],x['aerial_file'],x['ground_file']);require(k in rows and k not in out,'Replay row mismatch')
        orig=rows[k]['aerial_candidates']; new=x['aerial']['candidates'];require(len(orig)==len(new),'Replay candidate count')
        for i,(a,b) in enumerate(zip(orig,new)):
            require(b['thermal_candidate_index']==i and all(b.get(key)==val for key,val in a.items()),'Replay candidate mismatch')
            require(type(b['rgb_support']) is bool,'Invalid RGB support')
        out[k]=new
    return out

def associate(air,ground):
    edges={(i,j):math.dist(a['xy'],g['xyz'][:2]) for i,a in enumerate(air) for j,g in enumerate(ground) if a['xy'] is not None}
    eligible={k:d for k,d in edges.items() if d<=GATE_M}
    links={i:j for i,j in eligible if sum(k==i for k,l in eligible)==1 and sum(l==j for k,l in eligible)==1}
    return links,eligible

def build_row(cap,row,replay):
    t=row['aerial_stamp_ns'];gtime=row['ground_stamp_ns'];require(0<=t-gtime<=500_000_000,'Stale or future ground')
    ar=cap.indices['aerial'][row['aerial_file']];gr=cap.indices['ground'][row['ground_file']]
    require(ar.get('anchor_check') is True and ar.get('skew_ms')==0 and gr.get('skew_ms')==0,'Invalid stationary anchor or sensor sync')
    require(gr['target_frame']=='map','Unexpected ground coordinate frame')
    require(row['aerial_candidates']==ar['candidates'] and row['ground_evidence']==gr['evidence'] and row.get('ground_view_surface_median_m')==gr.get('view_surface_median_m'),'Join/source mismatch')
    k=(t,row['aerial_file'],row['ground_file']); aa=replay.get(k,ar['candidates']);air=[];ground=[]
    for i,c in enumerate(aa):
        require(c['status']=='THERMAL_DEPTH_HYPOTHESIS' and c['motion_authorized'] is False,'Invalid aerial hypothesis')
        xy=None if c.get('provisional_map_xy_m') is None else vec(c['provisional_map_xy_m'],2)
        warm=int(c['warm_pixels']); valid=int(c['valid_depth_pixels']);require(0<warm<=640*640 and 0<=valid<=warm,'Invalid pixel counts')
        observed=k in replay; supported=observed and c['rgb_support'];
        air.append(dict(id=f'A{i+1:02}',xy=xy,extent=vec(c['extent_world_m'],3),warm=warm/(640*640),valid=valid/warm,
                        observed=observed,supported=supported,conf=bounded(c['rgb_box']['confidence']) if supported else 0.,iou=bounded(c['bbox_iou']) if supported else 0.))
    evidence=gr['evidence']; hits=[c for c in evidence.get('candidates',[]) if c['status']=='RGB_THERMAL_DEPTH_CANDIDATE']
    # V1 source has one per-view surface estimate, not a per-box multi-target mapping.
    if gr.get('view_surface_median_m') is not None:
        require(len(hits)==1 and gr.get('track_id') is not None,'Cannot map multiple ground boxes to one surface')
        c=hits[0];ground.append(dict(id=f'G{gr["track_id"]}',xyz=vec(gr['view_surface_median_m'],3),conf=bounded(c['confidence']),warm=bounded(c['warm_box_fraction']),valid=bounded(c['valid_warm_depth_fraction']),continuity=bounded(c['local_continuity']),depth=float(c['depth_median_m']),age=(t-gtime)/500_000_000))
    elif hits: raise ValueError('Supported ground detection without per-view surface; not silently dropped')
    links,edges=associate(air,ground); slots=[]; ids=[]
    def add(a,g,amb=False,sep=None):
        f=dict.fromkeys(FEATURES,0.)
        if a:
            f.update(air_present=1.,air_warm_fraction=a['warm'],air_valid_fraction=a['valid'],air_rgb_observed=float(a['observed']),air_rgb_supported=float(a['supported']),air_rgb_conf=a['conf'],air_rgb_iou=a['iou'])
            if a['xy'] is not None:f.update(air_map_present=1.,air_x=a['xy'][0]/30.,air_y=a['xy'][1]/30.)
            f.update(zip(('air_extent_x','air_extent_y','air_extent_z'),[x/5. for x in a['extent']]))
        if g:
            f.update(ground_present=1.,ground_map_present=1.,ground_x=g['xyz'][0]/30.,ground_y=g['xyz'][1]/30.,ground_z=g['xyz'][2]/5.,ground_rgb_conf=g['conf'],ground_warm_fraction=g['warm'],ground_valid_fraction=g['valid'],ground_local_continuity=g['continuity'],ground_depth=g['depth']/30.,ground_age=g['age'])
        f.update(association_ambiguous=float(amb),association_provisional=float(sep is not None),air_ground_separation=0. if sep is None else sep/GATE_M)
        slots.append([f[k] for k in FEATURES]);ids.append({'air_id':a['id'] if a else None,'ground_id':g['id'] if g else None,'separation_m':sep,'ambiguous':amb})
    for i,a in enumerate(air):
        j=links.get(i);add(a,ground[j] if j is not None else None,j is None and any(k==i for k,l in edges),edges[i,j] if j is not None else None)
    for j,g in enumerate(ground):
        if j not in links.values():add(None,g,any(l==j for k,l in edges))
    require(len(slots)<=MAX_TARGETS,'Target capacity exceeded; no silent truncation')
    x=torch.zeros(MAX_TARGETS,len(FEATURES)); mask=torch.zeros(MAX_TARGETS,dtype=torch.bool)
    if slots:x[:len(slots)]=torch.tensor(slots);mask[:len(slots)]=True
    require(torch.isfinite(x).all(),'Nonfinite features')
    return x,mask,ids

class RescueSpatialMemoryV1(nn.Module):
    def __init__(self,dim=64):
        super().__init__();self.net=nn.Sequential(nn.Linear(len(FEATURES),64),nn.GELU(),nn.Linear(64,dim),nn.LayerNorm(dim))
    def forward(self,features,mask):
        tokens=self.net(features)*mask.unsqueeze(-1)
        return tokens,tokens.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)

def smoke(args):
    torch.manual_seed(42);torch.set_num_threads(args.threads);device=torch.device(args.device)
    cap=Capture(args.capture); replay=replay_index(args.replay,cap); records=[build_row(cap,r,replay) for r in cap.rows]
    x=torch.stack([r[0] for r in records]).to(device);mask=torch.stack([r[1] for r in records]).to(device)
    model=RescueSpatialMemoryV1().to(device).eval(); times=[]
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    with torch.inference_mode():
        y,p=model(x,mask);require(y.shape==(len(records),MAX_TARGETS,64) and p.shape==(len(records),64),'Shape');require(torch.isfinite(y).all(),'Finite');require(y[~mask].count_nonzero()==0,'Padding leak')
        empty=torch.zeros_like(mask);z,q=model(x,empty);require(z.count_nonzero()==0 and q.count_nonzero()==0,'Empty mask')
        perm=torch.arange(MAX_TARGETS-1,-1,-1,device=device);yp,pp=model(x[:,perm],mask[:,perm]);require(torch.allclose(yp,y[:,perm],atol=1e-5) and torch.allclose(pp,p,atol=1e-5),'Permutation consistency')
        changed=x.clone();changed[0,0,FEATURES.index('air_x')]+=0.5;yc,_=model(changed,mask);require((yc[0,0]-y[0,0]).abs().mean()>1e-6,'Position sensitivity')
        for _ in range(3):model(x[:1],mask[:1])
        for _ in range(10):
            sync();start=time.perf_counter();model(x[:1],mask[:1]);sync();times.append((time.perf_counter()-start)*1000)
    model.zero_grad(set_to_none=True);y,p=model(x,mask);(y[...,0].square().mean()+p[...,1].square().mean()).backward();require(all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in model.parameters()),'Gradient')
    require(associate([{'xy':[0,0]},{'xy':[.1,0]}],[{'xyz':[0,0,0]}])[0]=={},'Ambiguity gate')
    count=sum(v.numel() for v in model.parameters())
    report=dict(status='VLA_SPATIAL_SMOKE_PASS',device=str(device),rows=len(records),features=len(FEATURES),token_shape=list(y.shape),pooled_shape=list(p.shape),targets_per_row=mask.sum(1).tolist(),provisional_links_per_row=[sum(t['separation_m'] is not None for t in r[2]) for r in records],replay_rows=len(replay),rgb_supported_per_row=x[:,:,FEATURES.index('air_rgb_supported')].sum(1).int().tolist(),first_row_targets=records[0][2],parameters=count,median_forward_batch1_ms=statistics.median(times),finite=True,trained=False,weights_updated=False,motion_authorized=False,limitations=['stationary map anchor is provisional; no moving-frame alignment','per-view ground surface only; no future final track center','no persistent cross-session IDs or temporal tracking','replay RGB evidence applies only to exact matched row; missing is not negative','no robot pose, route, expert action, safety authorization or accuracy proof'])
    print(report['status'],json.dumps(report,allow_nan=False));return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--replay');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);raise SystemExit(smoke(p.parse_args()))
