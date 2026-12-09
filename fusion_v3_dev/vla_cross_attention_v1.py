#!/usr/bin/env python3
"""Offline untrained multimodal fusion. No action head, ROS, or actuation.
True masks mean present. Missing language suppresses task-conditioned outputs.
"""
import argparse
import json
import statistics
import time
import torch
from torch import nn
from vla_dataset_v1 import VLADataset
from vla_vision_v1 import RescueVisionV1
from vla_language_v1 import RescueLanguageV1, tokenize
from vla_spatial_memory_v1 import RescueSpatialMemoryV1, build_row, replay_index

DIM = 64


def check(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(DIM, 4, batch_first=True, dropout=0.)
        self.norm1 = nn.LayerNorm(DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 128), nn.GELU(), nn.Linear(128, DIM))

    def forward(self, q, context, valid):
        y, _ = self.attn(q, context, context, key_padding_mask=~valid, need_weights=False)
        x = self.norm1(q + y)
        return self.norm2(x + self.ff(x))


class RescueCrossAttentionV1(nn.Module):
    """252 vision tokens + 16 target slots + up to 160 language bytes.
    No position embedding on candidate slots: target permutation equivariance.
    A learned null key avoids an all-masked attention row.
    """
    def __init__(self):
        super().__init__()
        self.types = nn.Parameter(torch.empty(8, DIM))
        self.ground_pos = nn.Parameter(torch.empty(20, DIM))
        self.aerial_pos = nn.Parameter(torch.empty(64, DIM))
        self.null = nn.Parameter(torch.empty(1, 1, DIM))
        for p in (self.types, self.ground_pos, self.aerial_pos, self.null):
            nn.init.normal_(p, std=.02)
        self.language_cross = CrossBlock()
        self.target_cross = CrossBlock()

    def forward(self, ground, aerial, language, language_mask, memory, memory_mask, vision_mask=None):
        b = ground.shape[0]
        if vision_mask is None:
            vision_mask = torch.ones(b, 6, dtype=torch.bool, device=ground.device)
        g = ground + self.types[:3][None, :, None, :] + self.ground_pos[None, None, :, :]
        a = aerial + self.types[3:6][None, :, None, :] + self.aerial_pos[None, None, :, :]
        vm = torch.cat((vision_mask[:, :3, None].expand(-1,-1,20).reshape(b,60),
                        vision_mask[:, 3:, None].expand(-1,-1,64).reshape(b,192)),1)
        vis = torch.cat((g.reshape(b,60,DIM), a.reshape(b,192,DIM)),1)
        mem = memory + self.types[6]
        lang = language + self.types[7]
        null = self.null.expand(b,-1,-1)
        null_mask = torch.ones(b,1,dtype=torch.bool,device=ground.device)
        context = torch.cat((vis, mem, null),1)
        valid = torch.cat((vm,memory_mask,null_mask),1)
        # Explicit masking also prevents masked finite padding values from influencing K/V.
        context = context.masked_fill(~valid.unsqueeze(-1),0.)
        lang = lang.masked_fill(~language_mask.unsqueeze(-1),0.)
        conditioned = self.language_cross(lang,context,valid).masked_fill(~language_mask.unsqueeze(-1),0.)
        task = conditioned.sum(1)/language_mask.sum(1,keepdim=True).clamp_min(1)
        task_present = language_mask.any(1)
        target_valid = memory_mask & task_present[:,None]
        target_context = torch.cat((context,conditioned),1)
        target_context_mask = torch.cat((valid,language_mask),1)
        targets = self.target_cross(mem + task[:,None,:],target_context,target_context_mask)
        targets = targets.masked_fill(~target_valid.unsqueeze(-1),0.)
        return {'task':task,'language_tokens':conditioned,'targets':targets,
                'task_present':task_present,'target_mask':target_valid}


class RescueMultimodalV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = RescueVisionV1()
        self.language = RescueLanguageV1()
        self.spatial = RescueSpatialMemoryV1()
        self.cross = RescueCrossAttentionV1()

    def forward(self, ground, aerial, ids, language_mask, features, memory_mask, vision_mask=None):
        g,a = self.vision(ground,aerial)
        l,_,_ = self.language(ids,language_mask)
        m,_ = self.spatial(features,memory_mask)
        return self.cross(g,a,l,language_mask,m,memory_mask,vision_mask)


def smoke(args):
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    ds = VLADataset(args.capture)
    check(len(ds)>0,'Empty capture')
    replay = replay_index(args.replay, ds.capture)
    records = [build_row(ds.capture,r,replay) for r in ds.rows]
    sample = ds[0]
    g,a = (torch.as_tensor(sample[k]).unsqueeze(0).to(dev) for k in ('ground','aerial'))
    x,mm = (records[0][i].unsqueeze(0).to(dev) for i in (0,1))
    model = RescueMultimodalV1().to(dev).eval()
    def text_inputs(s):
        return tuple(v.to(dev) for v in tokenize([s]))
    ids,lm = text_inputs('Enkaz alanını güvenli keşfet.')
    ids2,lm2 = text_inputs('Kazazedeye yaklaşma.')
    blank,bm = text_inputs('')
    tests=[]
    def test(name,ok):
        check(ok,name);tests.append(name)
    def delta(x,y):return float((x-y).abs().mean())
    with torch.inference_mode():
        v1,v2=model.vision(g,a); l,_,_=model.language(ids,lm); m,_=model.spatial(x,mm)
        out=model(g,a,ids,lm,x,mm)
        test('shapes',out['task'].shape==(1,64) and out['targets'].shape==(1,16,64) and out['language_tokens'].shape==(1,160,64))
        test('finite',all(torch.isfinite(v).all() for v in out.values()))
        test('padding_zero',out['targets'][~mm].count_nonzero()==0 and out['language_tokens'][~lm].count_nonzero()==0)
        other=model(g,a,ids2,lm2,x,mm)
        responses={'language':delta(out['task'],other['task'])}
        for name,gg,aa in [('ground',v1+torch.randn_like(v1)*.3,v2),('aerial',v1,v2+torch.randn_like(v2)*.3)]:
            responses[name]=delta(out['task'],model.cross(gg,aa,l,lm,m,mm)['task'])
        responses['memory']=delta(out['task'],model.cross(v1,v2,l,lm,m+torch.randn_like(m)*.3,mm)['task'])
        test('all_inputs_sensitive',all(v>1e-6 for v in responses.values()))
        no_lang=model(g,a,blank,bm,x,mm)
        test('missing_instruction_zero',not no_lang['task_present'].any() and no_lang['task'].count_nonzero()==0 and no_lang['targets'].count_nonzero()==0 and not no_lang['target_mask'].any())
        no_mem=torch.zeros_like(mm); no_vis=torch.zeros(1,6,dtype=torch.bool,device=dev)
        empty=model.cross(v1,v2,l,lm,m,no_mem,no_vis)
        test('empty_context_finite',torch.isfinite(empty['task']).all() and empty['targets'].count_nonzero()==0)
        empty_all=model(g,a,blank,bm,x,no_mem,no_vis)
        test('all_missing_zero',empty_all['task'].count_nonzero()==0 and empty_all['targets'].count_nonzero()==0)
        perm=torch.arange(15,-1,-1,device=dev)
        permuted=model.cross(v1,v2,l,lm,m[:,perm],mm[:,perm])
        test('candidate_permutation',torch.allclose(out['task'],permuted['task'],atol=2e-5,rtol=1e-5) and torch.allclose(out['targets'][:,perm],permuted['targets'],atol=2e-5,rtol=1e-5))
        vm=torch.ones(1,6,dtype=torch.bool,device=dev);vm[:,0]=False
        masked=model.cross(v1,v2,l,lm,m,mm,vm)
        vg=v1.clone();vg[:,0]+=100
        mp=m.clone();mp[~mm]+=100
        lp=l.clone();lp[~lm]+=100
        changed=model.cross(vg,v2,lp,lm,mp,mm,vm)
        test('masked_values_do_not_leak',torch.allclose(masked['task'],changed['task'],atol=1e-6,rtol=1e-5) and torch.allclose(masked['targets'],changed['targets'],atol=1e-6,rtol=1e-5))
        # Actual recorded instructions stay missing; never substitute synthetic commands into dataset.
        recorded_present=[]
        for i,r in enumerate(ds.rows):
            ii,im=text_inputs(r.get('language_instruction') or '')
            s=ds[i]; xx,mask=records[i][:2]
            rr=model(torch.as_tensor(s['ground'])[None].to(dev),torch.as_tensor(s['aerial'])[None].to(dev),ii,im,xx[None].to(dev),mask[None].to(dev))
            recorded_present.append(bool(rr['task_present'].item()))
            if not im.any():check(rr['task'].count_nonzero()==0 and not rr['target_mask'].any(),'Missing command leaked')
        test('recorded_instructions_preserved',recorded_present==[bool((r.get('language_instruction') or '').strip()) for r in ds.rows])
        def bench(fn):
            for _ in range(3):fn()
            times=[]
            for _ in range(args.repeats):
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                start=time.perf_counter();fn()
                if dev.type=='cuda':torch.cuda.synchronize(dev)
                times.append((time.perf_counter()-start)*1000)
            return statistics.median(times)
        cross_ms=bench(lambda:model.cross(v1,v2,l,lm,m,mm))
        total_ms=bench(lambda:model(g,a,ids,lm,x,mm))
    model.zero_grad(set_to_none=True)
    out=model(g,a,ids,lm,x,mm)
    loss=out['task'][:,0].square().mean()+out['targets'][...,1].square().mean()
    loss.backward()
    groups={}
    for name in ('vision','language','spatial','cross'):
        ps=list(getattr(model,name).parameters())
        groups[name]=all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps) and any(p.grad.abs().sum()>0 for p in ps)
    test('end_to_end_gradients',all(groups.values()))
    result=dict(status='VLA_CROSS_ATTENTION_SMOKE_PASS',device=str(dev),rows=len(ds),replay_rows=len(replay),
        visual_tokens=252,task_shape=list(out['task'].shape),target_shape=list(out['targets'].shape),
        parameters=sum(p.numel() for p in model.parameters()),cross_parameters=sum(p.numel() for p in model.cross.parameters()),
        median_cross_ms=cross_ms,median_full_encoder_ms=total_ms,timing_repeats=args.repeats,
        recorded_instruction_present=recorded_present,expert_labeled_rows=sum(s['expert_action_label'] is not None for s in ds.rows),
        synthetic_response_mean_abs_delta=responses,gradient_groups=groups,tests=tests,trained=False,weights_updated=False,motion_authorized=False,
        limitations=['random weights; sensitivity is not comprehension or detection accuracy','synthetic commands only for wiring test; no action labels added','stationary provisional spatial anchors; no temporal policy or robot pose','no action or target scoring head, safety gate, navigation, ONNX or Gemstone benchmark','timing excludes I/O, tokenization and spatial preprocessing'])
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['status'],json.dumps(result,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--replay');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--repeats',type=int,default=10);p.add_argument('--out');args=p.parse_args()
    if args.threads<1 or args.repeats<1:p.error('positive threads and repeats required')
    smoke(args)
