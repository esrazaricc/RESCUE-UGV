"""Shared episode contract; strict separation by layout, timestamps, expert review."""
import json
from pathlib import Path
import numpy as np
from temporal import ACTIONS,INSTRUCTION


def local(root,p):
    q=(root/p).resolve()
    if not q.is_relative_to(root.resolve()) or not q.is_file():raise ValueError('missing or external file '+str(p))
    return q

def inspect(root):
    episodes=[];layouts={};ids=set()
    for p in sorted(Path(root).rglob('episode.json')):
        e=json.loads(p.read_text());split=e['split'];layout=e['layout_id'];ident=e['episode_id']
        if e['schema']!='RESCUE_EPISODE_V1' or split not in ('train','val','test') or not layout or not ident or ident in ids or layouts.setdefault(layout,split)!=split:raise ValueError('schema/split/layout/id '+str(p))
        if not e['instruction'].strip() or e['outcome'] not in ('success','failure','aborted') or len(e['steps'])<2:raise ValueError('instruction/outcome/steps '+str(p))
        ids.add(ident);previous_end=-1;previous_stamp=-1
        for i,s in enumerate(e['steps']):
            ts=s['stamps_ns'];t=ts['rgb'];end=s['action_end_ns'];start=s['action_start_ns']
            if s['step']!=i or s['expert_action'] not in ACTIONS or s['expert_approved'] is not True or s['action_result'] not in ('success','failure','cancelled','no_motion') or not all(type(x) is int for x in (t,start,end)) or not 0<t<=start<end or t<=previous_stamp or t<previous_end:raise ValueError('step/action/time '+ident+' '+str(i))
            for k in ('rgb','depth','lidar','odom','aerial','thermal'):
                present=s.get(k) is not None
                if k in ('rgb','depth','lidar','odom') and not present:raise ValueError('required modality '+k)
                if present:
                    if type(ts.get(k)) is not int or ts[k]<=0 or abs(ts[k]-t)>(1_500_000_000 if k=='aerial' else 120_000_000) or ts[k]>start:raise ValueError('sensor time '+k)
                    if k!='aerial' and ts[k]<previous_end:raise ValueError('sensor predates previous action end '+k)
                    if k!='odom':local(p.parent,s[k])
            if s.get('depth_unit')!='m' or s.get('depth_aligned_to_rgb') is not True or s.get('odom_frame')!='episode_relative' or len(s['odom'])!=5 or not np.isfinite(s['odom']).all():raise ValueError('calibration or odom '+ident)
            if s.get('thermal') is not None and s.get('thermal_unit') not in ('centikelvin','kelvin'):raise ValueError('thermal_unit must be explicit '+ident)
            previous_end=end;previous_stamp=t
        episodes.append((p.parent,e))
    if not episodes:raise ValueError('No episode.json: expert data not delivered; no training.')
    return episodes


def load(root,enc):
    from features import rgb_file,observation
    import hashlib
    data={s:[] for s in ('train','val','test')};seen={}
    for folder,e in inspect(root):
        xs=[];ys=[]
        for s in e['steps']:
            rgb=rgb_file(local(folder,s['rgb']));h=hashlib.sha256(rgb.tobytes()).hexdigest()
            if seen.setdefault(h,e['split'])!=e['split']:raise ValueError('identical RGB in multiple splits')
            dep=np.load(local(folder,s['depth']),allow_pickle=False)
            with np.load(local(folder,s['lidar']),allow_pickle=False) as z:scan={k:z[k] for k in ('ranges','angle_min','angle_increment','range_min','range_max')}
            aerial=rgb_file(local(folder,s['aerial'])) if s.get('aerial') else None;thermal=np.load(local(folder,s['thermal']),allow_pickle=False) if s.get('thermal') else None
            xs.append(observation(enc,rgb,dep,scan,s['odom'],aerial,thermal,s.get('thermal_unit')));ys.append(ACTIONS.index(s['expert_action']))
        data[e['split']].append((e['episode_id'],e['instruction'],np.stack(xs),np.asarray(ys,dtype=np.int64)))
        print('EPISODE_LOADED',e['episode_id'],len(xs),flush=True)
    return data
