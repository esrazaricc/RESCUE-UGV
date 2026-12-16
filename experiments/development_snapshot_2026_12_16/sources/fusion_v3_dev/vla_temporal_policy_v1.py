#!/usr/bin/env python3
"""Offline recurrent extension of Policy V1. No ROS, no actuation, no training.
Caller owns episode boundaries, task changes and timestamp validation. Hidden state
is explicit, never global. Prior actions must be observed execution, not proposals.
"""
import argparse, json, math, statistics, time
from pathlib import Path
import torch
from torch import nn
from vla_dataset_v1 import VLADataset, ACTIONS
from vla_language_v1 import tokenize
from vla_spatial_memory_v1 import build_row, replay_index
from vla_policy_v1 import RescuePolicyV1, MASK_SCORE, masked_ce

DIM=64
STATE_FIELDS=('map_x_over_30m','map_y_over_30m','sin_yaw','cos_yaw',
              'linear_x_over_1mps','angular_z_over_1radps','dt_over_2s')
MAX_GAP_NS=2_000_000_000

class RobotStateEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*len(STATE_FIELDS)+len(ACTIONS)+1,DIM),nn.GELU(),nn.Linear(DIM,DIM),nn.LayerNorm(DIM))
    def forward(self, state, mask, previous_executed):
        # -100 means unknown. No imputation from expert or shadow recommendation.
        if previous_executed.dtype!=torch.long or bool(((previous_executed!=-100)&((previous_executed<0)|(previous_executed>=len(ACTIONS)))).any()):
            raise ValueError('Invalid previous executed action')
        if not bool(torch.isfinite(state[mask]).all()): raise ValueError('Nonfinite observed state')
        known=previous_executed!=-100
        onehot=torch.nn.functional.one_hot(previous_executed.clamp(0,len(ACTIONS)-1),len(ACTIONS)).to(state.dtype)*known[:,None]
        features=torch.cat((state.masked_fill(~mask,0.),mask.to(state.dtype),onehot,known[:,None].to(state.dtype)),1)
        return self.net(features).masked_fill(~(mask.any(1)|known)[:,None],0.)

class RescueTemporalPolicyV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=RescuePolicyV1()
        self.robot=RobotStateEncoder()
        self.gru=nn.GRUCell(2*DIM,DIM)
        self.task_fuse=nn.Sequential(nn.Linear(2*DIM,DIM),nn.GELU(),nn.LayerNorm(DIM))
        self.target_fuse=nn.Sequential(nn.Linear(2*DIM,DIM),nn.GELU(),nn.LayerNorm(DIM))
    def initial(self,batch,device):
        return torch.zeros(batch,DIM,device=device,dtype=next(self.parameters()).dtype)
    def step(self,ground,aerial,ids,lm,features,mm,state,state_mask,previous_executed,hidden,reset,vision_mask=None):
        b=ground.shape[0]
        if vision_mask is None: vision_mask=torch.ones(b,6,dtype=torch.bool,device=ground.device)
        encoded=self.base.encoder(ground,aerial,ids,lm,features,mm,vision_mask)
        current=encoded['task_present'] & (vision_mask.any(1)|mm.any(1))
        # Fail closed for missing current instruction/context, clear prior context.
        h0=hidden.masked_fill((reset|~current)[:,None],0.)
        rs=self.robot(state,state_mask,previous_executed.masked_fill(reset,-100))
        h=self.gru(torch.cat((encoded['task'],rs),1),h0).masked_fill(~current[:,None],0.)
        task=self.task_fuse(torch.cat((encoded['task'],h),1)).masked_fill(~current[:,None],0.)
        candidates=encoded['target_mask'] & current[:,None]
        targets=self.target_fuse(torch.cat((encoded['targets'],h[:,None,:].expand_as(encoded['targets'])),2)).masked_fill(~candidates[:,:,None],0.)
        fused=dict(encoded,task=task,targets=targets,target_mask=candidates)
        return self.base.head(fused,current),h


def timeline(ds):
    """Only actual timestamp deltas exist in Capture V1. No pose/speed/action fields.
    Strictly increasing time within one capture; reset on gap or instruction change.
    """
    result=[]; last=None; old=None
    for r in ds.rows:
        t=r['aerial_stamp_ns']; text=r.get('language_instruction') or ''
        if type(t) is not int or (last is not None and t<=last): raise ValueError('Nonmonotonic timestamp')
        reset=last is None or t-last>MAX_GAP_NS or text!=old
        state=torch.zeros(1,len(STATE_FIELDS)); mask=torch.zeros_like(state,dtype=torch.bool)
        if not reset:state[0,-1]=(t-last)/MAX_GAP_NS;mask[0,-1]=True
        result.append((state,mask,torch.tensor([-100]),torch.tensor([reset])))
        last=t;old=text
    return result


def smoke(a):
    torch.manual_seed(42);torch.set_num_threads(a.threads);dev=torch.device(a.device)
    ds=VLADataset(a.capture); assert len(ds)>=3,'Need three pilot rows'
    replay=replay_index(a.replay,ds.capture); clocks=timeline(ds)
    model=RescueTemporalPolicyV1().to(dev).eval(); before=[p.detach().clone() for p in model.parameters()]
    def inputs(i,text):
        s=ds[i];x,mm,_=build_row(ds.capture,ds.rows[i],replay)
        ids,lm=tokenize([text]);return tuple(v.to(dev) for v in (torch.as_tensor(s['ground'])[None],torch.as_tensor(s['aerial'])[None],ids,lm,x[None],mm[None]))
    # Actual capture remains untouched. Synthetic commands/state for wiring tests only.
    rows=[inputs(i,r.get('language_instruction') or '') for i,r in enumerate(ds.rows)]
    command='Enkaz alanını güvenli keşfet.'
    synth=[inputs(i,command) for i in range(3)]
    def step(inp,i,h,*,state=None,mask=None,prev=None,reset=None,vision=None):
        s,m,p,r=(v.to(dev) for v in clocks[i]);return model.step(*inp,s if state is None else state,m if mask is None else mask,p if prev is None else prev,h,r if reset is None else reset,vision)
    h0=model.initial(1,dev); tests=[]
    def test(name,v):
        if not bool(v):raise RuntimeError('FAIL '+name)
        tests.append(name)
    def eq(x,y):return torch.allclose(x,y,atol=2e-5,rtol=1e-5)
    def equal_out(x,y):return all(eq(x[k],y[k]) for k in x)
    with torch.inference_mode():
        actual=[];h=h0
        for i,inp in enumerate(rows):
            o,h=step(inp,i,h);actual.append(bool(o['score_available'].item()))
            if not inp[3].any():assert not o['score_available'].any() and h.count_nonzero()==0
        test('recorded_missing_preserved',actual==[bool(r[3].any()) for r in rows])
        o0,h1=step(synth[0],0,h0);o1,h2=step(synth[1],1,h1);o2,h3=step(synth[2],2,h2)
        test('shapes',o0['action_logits'].shape==(1,5) and o0['target_logits'].shape==(1,17) and h1.shape==(1,64))
        test('finite',all(torch.isfinite(t).all() for t in list(o2.values())+[h3]))
        cold,hcold=step(synth[1],1,h0)
        test('history_sensitive',(h2-hcold).abs().mean()>1e-6 and (o1['action_logits']-cold['action_logits']).abs().mean()>1e-6)
        reset=torch.ones(1,dtype=torch.bool,device=dev)
        rr,rh=step(synth[1],1,h1,reset=reset);rc,ch=step(synth[1],1,h0,reset=reset)
        test('episode_reset',equal_out(rr,rc) and eq(rh,ch))
        # Change only later step; replay prefix identically with explicit state.
        future=list(synth[2]);future[0]=torch.zeros_like(future[0]);f0,fh1=step(synth[0],0,h0);f1,fh2=step(synth[1],1,fh1);_,fh3=step(future,2,fh2)
        test('causal_prefix',equal_out(o0,f0) and equal_out(o1,f1) and eq(h2,fh2) and not eq(h3,fh3))
        s,m,_,_= (v.to(dev) for v in clocks[1]);bad=s.clone();bad[~m]=float('nan')
        mo,mh=step(synth[1],1,h1,state=bad)
        test('unknown_state_masked',equal_out(mo,o1) and eq(mh,h2))
        sm=m.clone();sm[:,:6]=True;ss=s.clone();ss[0,:6]=torch.tensor([.1,.2,0.,1.,.1,.2],device=dev)
        so,sh=step(synth[1],1,h1,state=ss,mask=sm)
        test('observed_robot_state_sensitive',not eq(sh,h2) and not eq(so['action_logits'],o1['action_logits']))
        po,ph=step(synth[1],1,h1,prev=torch.tensor([0],device=dev))
        test('previous_execution_sensitive',not eq(ph,h2) and not eq(po['action_logits'],o1['action_logits']))
        ro,rp=step(synth[1],1,h1,reset=reset,prev=torch.tensor([0],device=dev))
        test('previous_execution_reset',equal_out(ro,rr) and eq(rp,rh))
        bo,bh=step(inputs(1,''),1,h1)
        test('missing_command_clears_history',not bo['score_available'].any() and bh.count_nonzero()==0 and (bo['action_logits']==MASK_SCORE).all())
        empty=list(synth[1]);empty[5]=torch.zeros_like(empty[5]);eo,eh=step(empty,1,h1,vision=torch.zeros(1,6,dtype=torch.bool,device=dev))
        test('missing_context_clears_history',not eo['score_available'].any() and eh.count_nonzero()==0)
        perm=torch.arange(15,-1,-1,device=dev);p=list(synth[1]);p[4]=p[4][:,perm];p[5]=p[5][:,perm];qo,qh=step(p,1,h1)
        test('target_permutation',eq(qh,h2) and eq(qo['action_logits'],o1['action_logits']) and eq(qo['target_logits'][:,:16],o1['target_logits'][:,:16][:,perm]) and eq(qo['target_logits'][:,16],o1['target_logits'][:,16]))
        # Synthetic timestamp reset checks without mutating actual rows.
        from types import SimpleNamespace
        demo=SimpleNamespace(rows=[{'aerial_stamp_ns':1,'language_instruction':'a'},{'aerial_stamp_ns':2,'language_instruction':'a'},{'aerial_stamp_ns':3,'language_instruction':'b'},{'aerial_stamp_ns':3+MAX_GAP_NS+1,'language_instruction':'b'}])
        test('gap_and_task_reset',[bool(x[3].item()) for x in timeline(demo)]==[True,False,True,True])
        try:timeline(SimpleNamespace(rows=[demo.rows[0],demo.rows[0]])); rejected=False
        except ValueError:rejected=True
        test('nonmonotonic_time_rejected',rejected)
        for _ in range(3):step(synth[1],1,h1)
        times=[]
        for _ in range(a.repeats):
            if dev.type=='cuda':torch.cuda.synchronize(dev)
            start=time.perf_counter();step(synth[1],1,h1)
            if dev.type=='cuda':torch.cuda.synchronize(dev)
            times.append((time.perf_counter()-start)*1000)
    # Synthetic gradients across two time steps. No optimizer step, no recorded labels added.
    model.zero_grad(set_to_none=True)
    first,h=step(synth[0],0,h0);h.retain_grad();out,_=step(synth[1],1,h,state=ss,mask=sm,prev=torch.tensor([0],device=dev))
    target=int(torch.where(out['target_mask'][0,:16])[0][0])
    loss=masked_ce(out['action_logits'],out['action_mask'],torch.tensor([1],device=dev))+masked_ce(out['target_logits'],out['target_mask'],torch.tensor([target],device=dev));loss.backward()
    groups={n:any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in mod.parameters()) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters()) for n,mod in [('base',model.base),('robot',model.robot),('gru',model.gru),('task_fuse',model.task_fuse),('target_fuse',model.target_fuse)]}
    test('backprop_through_time',h.grad is not None and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0 and all(groups.values()))
    test('no_weight_update',all(torch.equal(x,p) for x,p in zip(before,model.parameters())))
    count=sum(p.numel() for p in model.parameters());base=sum(p.numel() for p in model.base.parameters())
    report=dict(status='VLA_TEMPORAL_SMOKE_PASS',device=str(dev),rows=len(ds),replay_rows=len(replay),parameters=count,base_parameters=base,added_parameters=count-base,fp32_parameter_bytes=count*4,hidden_shape=list(h0.shape),state_fields=list(STATE_FIELDS),observed_robot_pose_rows=0,observed_robot_velocity_rows=0,previous_executed_action_rows=0,observed_dt_rows=sum(bool(m[0,-1]) for _,m,_,_ in clocks),actual_score_available=actual,expert_labeled_rows=sum(bool(ds[i]['label_valid']) for i in range(len(ds))),median_step_ms=statistics.median(times),timing_repeats=a.repeats,gradient_groups=groups,tests=tests,trained=False,weights_updated=False,motion_authorized=False,limitations=['random weights; synthetic sequence tests only, no learned temporal behavior','Capture V1 lacks measured robot pose, velocity and executed actions; only timestamp delta is populated','current target slots only; no persistent target identity or recovery of disappeared candidates','caller must reset state for task, episode, timestamp or source change; gap threshold 2 s experimental','no ROS, safety clearance, execution, ONNX or Gemstone test','timing excludes I/O, tokenization, spatial preprocessing and YOLO'])
    if a.out:Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['status'],json.dumps(report,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--replay');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--repeats',type=int,default=10);p.add_argument('--out');a=p.parse_args()
    if min(a.threads,a.repeats)<1:p.error('positive threads and repeats required')
    smoke(a)
