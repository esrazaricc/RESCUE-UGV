#!/usr/bin/env python3
"""Offline, untrained discrete action/target policy prototype. No ROS or actuator API.
Scores are NOT commands; masks express score availability, NOT clearance.
Target slot 16 = explicit NO_TARGET, distinct from unknown/ignore (-100).
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from vla_dataset_v1 import VLADataset, ACTIONS
from vla_language_v1 import tokenize
from vla_spatial_memory_v1 import build_row, replay_index, MAX_TARGETS
from vla_cross_attention_v1 import RescueMultimodalV1

DIM = 64
NO_TARGET = MAX_TARGETS
IGNORE = -100
MASK_SCORE = -10000.0

class RescuePolicyHeadV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.action = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, len(ACTIONS)))
        self.target = nn.Sequential(nn.Linear(2*DIM, DIM), nn.GELU(), nn.Linear(DIM, 1))
        self.no_target = nn.Linear(DIM, 1)

    def forward(self, encoded, context_present):
        task = encoded['task']
        valid = encoded['task_present'] & context_present
        candidates = encoded['target_mask'] & valid[:, None]
        act_mask = valid[:, None].expand(-1, len(ACTIONS))
        target_mask = torch.cat((candidates, valid[:, None]), dim=1)
        # Mask padded target representations before scoring.
        targets = encoded['targets'].masked_fill(~candidates.unsqueeze(-1), 0.)
        task = task.masked_fill(~valid.unsqueeze(-1), 0.)
        scores = self.target(torch.cat((targets, task[:,None,:].expand_as(targets)), -1)).squeeze(-1)
        scores = torch.cat((scores, self.no_target(task)), 1)
        return {'action_logits': self.action(task).masked_fill(~act_mask, MASK_SCORE),
                'target_logits': scores.masked_fill(~target_mask, MASK_SCORE),
                'action_mask': act_mask, 'target_mask': target_mask,
                'score_available': valid}

class RescuePolicyV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RescueMultimodalV1()
        self.head = RescuePolicyHeadV1()

    def forward(self, ground, aerial, ids, language_mask, features, memory_mask, vision_mask=None):
        if vision_mask is None:
            vision_mask = torch.ones(ground.shape[0],6,dtype=torch.bool,device=ground.device)
        # Input image tensors are finite under the Dataset V1 contract.
        encoded = self.encoder(ground,aerial,ids,language_mask,features,memory_mask,vision_mask)
        return self.head(encoded, vision_mask.any(1) | memory_mask.any(1))


def masked_ce(logits, mask, labels):
    """Strict supervised loss. Unknown labels are ignored, never converted to STOP/NO_TARGET.
    Empty supervision is rejected; callers can skip optional target loss explicitly.
    """
    if labels.shape != (logits.shape[0],) or labels.dtype != torch.long:
        raise ValueError('Label shape/type mismatch')
    use = labels != IGNORE
    if not bool(use.any()):
        raise ValueError('NO_EXPLICIT_LABELS')
    y = labels[use]
    if bool(((y < 0) | (y >= logits.shape[1])).any()):
        raise ValueError('Label index out of range')
    if not bool(mask[use].gather(1,y[:,None]).all()):
        raise ValueError('Label points to masked slot')
    return F.cross_entropy(logits[use].masked_fill(~mask[use],float('-inf')), y)


def smoke(args):
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    ds = VLADataset(args.capture)
    if not len(ds): raise ValueError('Empty capture')
    replay = replay_index(args.replay, ds.capture)
    records = [build_row(ds.capture,r,replay) for r in ds.rows]
    model = RescuePolicyV1().to(dev).eval()
    before = [p.detach().clone() for p in model.parameters()]
    def inputs(i, text):
        s = ds[i]
        g,a = [torch.as_tensor(s[k])[None].to(dev) for k in ('ground','aerial')]
        ids,lm = [v.to(dev) for v in tokenize([text])]
        x,mm = [v[None].to(dev) for v in records[i][:2]]
        return g,a,ids,lm,x,mm
    inp=inputs(0,'Enkaz alanını güvenli keşfet.') # synthetic, never recorded label
    g,a,ids,lm,x,mm=inp
    tests=[]
    def test(name,ok):
        if not bool(ok): raise RuntimeError('FAIL: '+name)
        tests.append(name)
    def rejects(fn):
        try: fn()
        except ValueError: return True
        return False
    with torch.inference_mode():
        out=model(*inp)
        test('shapes',out['action_logits'].shape==(1,5) and out['target_logits'].shape==(1,17))
        test('finite',all(torch.isfinite(t).all() for t in out.values()))
        test('valid_slots',torch.equal(out['target_mask'][:,:16],mm) and out['target_mask'][0,NO_TARGET] and out['action_mask'].all())
        test('masked_slots', (out['target_logits'][~out['target_mask']]==MASK_SCORE).all())
        blank=inputs(0,''); bo=model(*blank)
        test('missing_instruction_no_scores',not bo['score_available'].any() and not bo['action_mask'].any() and not bo['target_mask'].any() and (bo['action_logits']==MASK_SCORE).all())
        no_mem=torch.zeros_like(mm); no_vis=torch.zeros(1,6,dtype=torch.bool,device=dev)
        z=model(g,a,ids,lm,x,no_mem)
        test('empty_targets_only_no_target',z['target_mask'].sum()==1 and z['target_mask'][0,NO_TARGET])
        z=model(g,a,ids,lm,x,no_mem,no_vis)
        test('missing_context_no_scores',not z['score_available'].any() and not z['target_mask'].any())
        perm=torch.arange(15,-1,-1,device=dev)
        p=model(g,a,ids,lm,x[:,perm],mm[:,perm])
        test('candidate_permutation',torch.allclose(out['action_logits'],p['action_logits'],atol=3e-5,rtol=1e-5) and torch.allclose(out['target_logits'][:,:16][:,perm],p['target_logits'][:,:16],atol=3e-5,rtol=1e-5) and torch.allclose(out['target_logits'][:,16],p['target_logits'][:,16],atol=3e-5,rtol=1e-5))
        xx=x.clone();xx[~mm]+=100
        p=model(g,a,ids,lm,xx,mm)
        test('padding_does_not_leak',torch.allclose(out['action_logits'],p['action_logits'],atol=2e-5,rtol=1e-5) and torch.allclose(out['target_logits'],p['target_logits'],atol=2e-5,rtol=1e-5))
        available=[]
        for i,r in enumerate(ds.rows):
            q=model(*inputs(i,r.get('language_instruction') or ''))
            available.append(bool(q['score_available'].item()))
        test('actual_missing_commands_preserved',all(av==bool((r.get('language_instruction') or '').strip()) for av,r in zip(available,ds.rows)))
        test('ignore_rejected',rejects(lambda:masked_ce(out['action_logits'],out['action_mask'],torch.tensor([IGNORE],device=dev))))
        invalid=(~out['target_mask'][0]).nonzero().flatten()
        if len(invalid):
            test('masked_label_rejected',rejects(lambda:masked_ce(out['target_logits'],out['target_mask'],invalid[:1])))
        test('explicit_no_target_loss_finite',torch.isfinite(masked_ce(out['target_logits'],out['target_mask'],torch.tensor([NO_TARGET],device=dev))))
        def bench(fn):
            for _ in range(3):fn()
            tt=[]
            for _ in range(args.repeats):
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                start=time.perf_counter();fn()
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                tt.append((time.perf_counter()-start)*1000)
            return statistics.median(tt)
        enc=model.encoder(*inp)
        context=torch.ones(1,dtype=torch.bool,device=dev)
        head_ms=bench(lambda:model.head(enc,context))
        full_ms=bench(lambda:model(*inp))
    # Synthetic loss test only, no optimizer or update, no data labels written.
    model.zero_grad(set_to_none=True)
    q=model(*inp)
    valid_targets=mm[0].nonzero().flatten()
    y=valid_targets[:1] if len(valid_targets) else torch.tensor([NO_TARGET],device=dev)
    loss=masked_ce(q['action_logits'],q['action_mask'],torch.tensor([0],device=dev))+masked_ce(q['target_logits'],q['target_mask'],y)
    loss.backward()
    modules={'vision':model.encoder.vision,'language':model.encoder.language,'spatial':model.encoder.spatial,'cross':model.encoder.cross,'action':model.head.action,'target':model.head.target,'no_target':model.head.no_target}
    groups={k:bool(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()) and any(p.grad.abs().sum()>0 for p in m.parameters())) for k,m in modules.items()}
    # Actual capture has valid target candidates; reject a fixture with no target gradient.
    test('end_to_end_gradients',all(groups.values()))
    test('no_weight_update',all(torch.equal(p,b) for p,b in zip(model.parameters(),before)))
    count=sum(p.numel() for p in model.parameters())
    result=dict(status='VLA_POLICY_SMOKE_PASS',device=str(dev),rows=len(ds),replay_rows=len(replay),actions=list(ACTIONS),target_slots=17,no_target_index=NO_TARGET,ignore_index=IGNORE,action_shape=list(q['action_logits'].shape),target_shape=list(q['target_logits'].shape),parameters=count,head_parameters=sum(p.numel() for p in model.head.parameters()),fp32_parameter_bytes=count*4,median_head_ms=head_ms,median_full_policy_ms=full_ms,timing_repeats=args.repeats,recorded_score_available=available,expert_labeled_rows=sum(ds[i]['label_valid'] for i in range(len(ds))),target_supervision_available=False,gradient_groups=groups,tests=tests,trained=False,weights_updated=False,motion_authorized=False,limitations=['random weights: no action or target accuracy claim','synthetic loss for wiring only, no optimizer or training','score masks indicate input availability, not safety or reachability','NO_TARGET is not STOP and is not an unknown label','stationary provisional target slots, no persistent IDs, temporal state, robot pose or route','no safety integration, ROS, execution, ONNX or Gemstone test','timing excludes data I/O, tokenization, spatial preprocessing and YOLO'])
    if args.out:Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['status'],json.dumps(result,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--replay');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--repeats',type=int,default=10);p.add_argument('--out');a=p.parse_args()
    if a.threads<1 or a.repeats<1:p.error('positive threads and repeats required')
    smoke(a)
