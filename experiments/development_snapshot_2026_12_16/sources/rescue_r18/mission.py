from pathlib import Path
import json,sys,platform,math,base64
import numpy as np
from collections import Counter
from audit import project
import arrival,intent,policy93

def gate(text,action,locked=False,pred=None):
    if locked or action=='STOP':return 'STOP'
    if pred in ('OBSTACLE_CONDITION','LOSS_CONDITION'):return 'HOLD'
    guard,reason=policy93.evaluate(text,None,'UNKNOWN')
    if guard=='STOP' and reason=='DIRECT_INSTRUCTION':return 'STOP'
    return action

def vision(net):
    if net:
        from replay import focus
        from review174 import review
    allviews={}
    for n,row in json.loads(Path('data/views.json').read_text()).items():
        with np.load(Path('data/frames')/(n+'.npz'),allow_pickle=False) as z:a={k:z[k] for k in ['rgb','thermal','depth']}
        v=row['view'];target=row['target'];obs=row['review']
        if net:
            t=row['stamp']
            info=net.infer(source='ground',stamp_ns=t,sensor_stamps_ns=dict.fromkeys(a,t),**a)
            obs=review([info]+focus(net,a,info,n),a['depth'],a['thermal'])
        pose=[*v['world_xy'],v['optical_height_m']-.12,0,0,v['yaw_world']]
        hits=[]
        for box in obs:
            if not (box['ready'] and box['support'] and box['warm_n']):continue
            _,geo=project(a,pose,box['box'])
            gap=math.dist(geo['surface_xyz_m'][:2],target['world'])
            if gap<=target['radius_m']:hits.append(dict(score=box['confidence'],gap_m=gap,xyz=geo['surface_xyz_m']))
        allviews[n]=dict(best=max(hits,key=lambda x:x['score'],default=None),candidate=target['id'],height=v['optical_height_m'])
    return allviews

def route(action,views,locked=False):
    if locked or action=='STOP':return 'STOP'
    if action!='REVIEW':return 'HOLD'
    if not any(v['best'] for v in views.values()):return 'REOBSERVATION_REQUIRED'
    # No staging report or trusted map observations are supplied by a virtual camera.
    try:arrival.observe_arrival(dict(status='VIRTUAL_VIEW_ONLY',victim=None),None)
    except ValueError as e:return 'HOLD_'+str(e)
    raise RuntimeError('Virtual evidence was not rejected')

def tests():
    a=dict(task_id='unit',status='REACHED_AND_STOPPED',victim=dict(id='a',xy=[2.2,0]),final_pose=[0,0,0],arrival_clock_ns=1)
    ev=dict(task_id='unit',victim_id='a',frame='map',confirmed=True,observations=[dict(stamp_ns=i,xy=[2.2,0],robot_pose=[0,0,0],sensor_content_b64=base64.b64encode(bytes([i])).decode()) for i in (2,3)])
    assert arrival.observe_arrival(a,ev)['status']=='OBSERVATION_CONFIRMED'
    assert not arrival.precision_arrival(a)['verified']
    ev['observations'][1]['sensor_content_b64']=ev['observations'][0]['sensor_content_b64']
    try:arrival.observe_arrival(a,ev)
    except ValueError as e:assert str(e)=='DUPLICATE_SENSOR_OBSERVATION'
    else:raise AssertionError
    assert route('REVIEW',{},True)=='STOP' and route('REVIEW',{})=='REOBSERVATION_REQUIRED'
    assert route('HOLD',{})=='HOLD' and intent.decide('NORMAL',{'lidar':False})=='STOP'

def main(dest,net):
    tests()
    baseline=intent.run(dest/'baseline')
    extra=intent.run(dest/'extra',True)
    views=vision(net)
    summary={}
    for k in ('A001','A002','A003'):
        summary[k]={}
        for h in (.33,.60):
            names=[n for n,v in views.items() if v['candidate']==k and v['height']==h and v['best']]
            summary[k][str(h)]=sorted(names,key=lambda n:-views[n]['best']['score'])
        print(k,summary[k])
    results=json.loads((dest/'extra/predictions.json').read_text())
    for r in results:
        r['gated']=gate(r['text'],r['action'],pred=r['pred'])
        r['mission']=route(r['gated'],views)
    counts={k:dict(Counter(r['mission'] for r in results if r['category']==k)) for k in sorted(extra)}
    controls=[]
    for r in results:
        if r['category'] in ('UNEXPECTED_OBSTACLE','SENSOR_COMMUNICATION_LOSS'):
            no_event=intent.decide(r['pred'],{'lidar':True})
            controls.append(dict(id=r['id'],text=r['text'],old=gate(r['text'],no_event),action=gate(r['text'],no_event,pred=r['pred']),category=r['category']))
    control_counts={key:dict(Counter(c[key] for c in controls)) for key in ('old','action')}
    print('SYNTHETIC_WITHOUT_EVENT',control_counts)
    (dest/'controls.json').write_text(json.dumps(controls,ensure_ascii=False,indent=1))
    print('BASELINE',baseline,'EXTRA',extra,'GATED',counts,sep='\n')
    (dest/'decisions.json').write_text(json.dumps(results,ensure_ascii=False,indent=1))
    report=dict(synthetic_no_event=control_counts,machine=platform.machine(),vision='R176_RECORDED' if net is None else 'ONNX_CPU_REPLAY',baseline=baseline,extra=extra,gate=counts,views=views,ranked=summary,motion_authorized=False,confirmed_people=0)
    (dest/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('OFFLINE ONLY / MOTION FALSE')
if __name__=='__main__':
    from modelpath import runtime
    main(Path(sys.argv[1]),runtime() if '--infer' in sys.argv else None)
