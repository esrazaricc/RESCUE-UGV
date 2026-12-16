#!/usr/bin/env python3
"""Read-only fresh ROS2 snapshot and separate V4/ONNX shadow inference.
No motion, no navigation, no health/registration certification.
"""
import argparse, hashlib, json, time, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np

TOPICS={'ground_rgb':'/rescue_ugv/camera','ground_depth':'/rescue_ugv/depth','ground_thermal':'/rescue_ugv/thermal','aerial_rgb':'/aerial/rgb','aerial_depth':'/aerial/depth','aerial_thermal':'/aerial/thermal'}
MODS=('rgb','thermal','depth')

def require(ok,msg):
    if not ok: raise ValueError(msg)

def decode(key,msg):
    src,mod=key.split('_'); h,w=(240,320) if src=='ground' else (640,640)
    enc,dt,c={'rgb':('rgb8','u1',3),'thermal':('mono16','u2',1),'depth':('32FC1','f4',1)}[mod]
    require((msg.height,msg.width,msg.encoding)==(h,w,enc),f'{key} unexpected image contract')
    dtype=np.dtype(dt).newbyteorder('>' if msg.is_bigendian else '<'); width=w*c*dtype.itemsize
    require(msg.step>=width and len(msg.data)==h*msg.step,f'{key} invalid step/data')
    packed=np.frombuffer(bytes(msg.data),np.uint8).reshape(h,msg.step)[:,:width].copy()
    shape=(h,w,c) if c==3 else (h,w)
    return packed.view(dtype).reshape(shape).astype(np.dtype(dt),copy=True)

def common(buff):
    return set.intersection(*(set(v) for v in buff.values()))

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def capture(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from sensor_msgs.msg import Image
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    buff={k:OrderedDict() for k in TOPICS};counts={k:0 for k in TOPICS};errors=[]
    rclpy.init();node=Node('rescue_live_v4_snapshot');qos=QoSProfile(depth=20,reliability=ReliabilityPolicy.BEST_EFFORT)
    def cb(key,msg):
        counts[key]+=1;t=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)
        try:
            require(t>0 and bool(msg.header.frame_id),'invalid stamp/frame')
            arr=decode(key,msg)
            buff[key][t]=(arr,dict(stamp_ns=t,frame_id=msg.header.frame_id,encoding=msg.encoding,received_monotonic_ns=time.monotonic_ns()))
            while len(buff[key])>48:buff[key].popitem(last=False)
        except ValueError as e:
            if len(errors)<20:errors.append(str(e))
    subs=[node.create_subscription(Image,v,lambda m,k=k:cb(k,m),qos) for k,v in TOPICS.items()]
    start=time.monotonic();last=start;seen=set();rows=[]
    try:
        while time.monotonic()-start<a.timeout and len(rows)<a.count:
            rclpy.spin_once(node,timeout_sec=.1)
            for stamp in sorted(common(buff)):
                items={k:buff[k].pop(stamp) for k in TOPICS};arrays={k:v[0] for k,v in items.items()};meta={k:v[1] for k,v in items.items()}
                h=hashlib.sha256()
                for k in TOPICS:h.update(arrays[k].tobytes())
                digest=h.hexdigest()
                if digest in seen:continue
                seen.add(digest);index=len(rows);fn=f'snapshot_{index:03d}.npz'
                np.savez_compressed(out/fn,**arrays)
                row=dict(file=fn,stamp_ns=stamp,sensor_sha256=digest,sensors=meta);rows.append(row)
                print('LIVE_EXACT_SNAPSHOT',index,stamp,digest,flush=True)
                if len(rows)>=a.count:break
            if time.monotonic()-last>=5:
                print('COUNTS',counts,'unique',len(rows),flush=True);last=time.monotonic()
    finally:
        node.destroy_node();rclpy.shutdown()
        dump(out/'CAPTURE.json',dict(status='CAPTURE_COMPLETE' if rows else 'NO_EXACT_JOINT_SNAPSHOT',rows=rows,counts=counts,decode_errors=errors,requested_unique=a.count,unique_joint_inputs=len(rows),motion_authorized=False))
    require(rows,'No exact joint snapshot; inspect CAPTURE.json. No tolerance or stale fallback.')
    print('LIVE_CAPTURE_PASS',len(rows),flush=True)

def infer(a):
    from rescue_v4_masked_shadow_v2 import validate, MODEL_SHA, REPLAY_SHA, GROUND_SHA,AIR_SHA,ACTIONS
    from rescue_v4_memory_adapter_v1 import adapt,sha
    from rescue_vla_masked_export_v2 import session,verify,NAMES,OUT
    from rescue_persistent_shadow_guard_v1 import PersistentShadowGuard
    from vla_dataset_v1 import encode
    from PIL import Image,ImageDraw
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);root=Path(a.capture);manifest=json.loads((root/'CAPTURE.json').read_text())
    require(manifest['status']=='CAPTURE_COMPLETE' and manifest['rows'],'No valid capture')
    runtime=Path(a.runtime).resolve();bundle=Path(a.bundle).resolve();alt=Path(a.aerial_model).resolve()
    model=bundle/'rescue_vla_masked_initial_v2.onnx';replay=bundle/'masked_v2_board_replay.npz'
    require(sha(model)==MODEL_SHA and sha(replay)==REPLAY_SHA and sha(alt)==AIR_SHA,'model/replay hash')
    cfg=json.loads((runtime/'config.json').read_text());gp=(runtime/cfg['ground']['model']['path']).resolve();require(sha(gp)==GROUND_SHA,'ground model hash')
    cfg['ground']['model']['path']=str(gp);cfg['aerial']['model'].update(name='FP32_320',path=str(alt),sha256=AIR_SHA,imgsz=320)
    dump(out/'config.json',cfg);sys.path.insert(0,str(runtime));from perception_runtime import PerceptionRuntime
    rt=PerceptionRuntime(out/'config.json');info=rt.model_info();require(all(info[s]['providers']==['CPUExecutionProvider'] for s in ('ground','aerial')),'provider')
    ss=session(model)
    with np.load(replay,allow_pickle=False) as z:
        base={k:z['v4_current__in__'+k].copy() for k in NAMES};verify(ss.run(OUT,base),[z['v4_current__out__'+k] for k in OUT])
    rows=[];seen=set();last=None
    for i,r in enumerate(manifest['rows']):
        stamp=r['stamp_ns'];require(last is None or stamp>last,'nonmonotonic stamp');last=stamp
        with np.load(root/r['file'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in TOPICS}
        h=hashlib.sha256()
        for k in TOPICS:h.update(arrays[k].tobytes());require(r['sensors'][k]['stamp_ns']==stamp,'timestamp mismatch')
        require(h.hexdigest()==r['sensor_sha256'] and h.hexdigest() not in seen,'hash mismatch or duplicate');seen.add(h.hexdigest())
        raw={s:{k:arrays[s+'_'+k] for k in MODS} for s in ('ground','aerial')};start=time.perf_counter()
        results={s:rt.infer(s,stamp,**raw[s],sensor_stamps_ns={k:stamp for k in MODS}) for s in raw}
        for s,result in results.items():
            require(all(result['sensor_status'].get(k)=='ok' for k in MODS),'sensor invalid: '+s)
            im=Image.fromarray(raw[s]['rgb']);dr=ImageDraw.Draw(im)
            for c in result['candidates']:
                box=c['bbox_xyxy'];color='lime' if c['rgb_support'] and c['thermal_support'] and c['depth_valid'] else 'orange'
                dr.rectangle(box,outline=color,width=2);dr.text((max(0,box[0]),max(0,box[1]-12)),str(c['candidate_id']).split('_')[-1],fill=color)
            im.save(out/f'{i:03d}_{s}_candidates.png')
        p=adapt(results['ground'],results['aerial']);d=dict(base,ground=encode(raw['ground'])[None],aerial=encode(raw['aerial'])[None],features=np.array(p['features'],np.float32)[None],mm=np.array(p['mm'],bool)[None],feature_valid=np.array(p['feature_valid'],bool)[None],vision_mask=np.ones((1,6),bool))
        validate(d,base);y=ss.run(OUT,d);require(all(np.isfinite(x).all() for x in y),'invalid output');idx=int(np.argmax(y[0][0]));available=bool(y[4].item());require(not available or bool(y[2][0,idx]),'invalid action mask');proposal=ACTIONS[idx] if available else None
        guard=PersistentShadowGuard(out/'persistent_guard').review(proposal,operator_stop=False,health_ok=False,target_verified=False,route_verified=False,reset_requested=False,stopped_confirmed=False)
        require(guard['stop_latched'] and guard['motion_authorized'] is False,'guard invariant')
        row=dict(stamp_ns=stamp,counts={s:results[s]['candidate_count'] for s in results},active_slots=p['active_slots'],review_candidates=len(p['review_candidates']),proposal=proposal,action_logits=y[0][0].tolist(),guard=guard,motion_authorized=False)
        dump(out/f'row_{i:03d}.json',dict(summary=row,perception=results,packet=p));rows.append(row);print('LIVE_SNAPSHOT_SHADOW',json.dumps(row),flush=True)
    dump(out/'REPORT.json',dict(status='LIVE_CAPTURE_SHADOW_COMPLETE',rows=rows,unique_joint_inputs=len(rows),models=info,registration_validated=False,target_selection_validated=False,health_telemetry_available=False,temporal_reset_each_row=True,motion_authorized=False,deployment_ready=False))
    print('LIVE_CAPTURE_SHADOW_COMPLETE',out,flush=True)

def selftest():
    from types import SimpleNamespace as M
    for key in TOPICS:
        s,m=key.split('_');h,w=(240,320) if s=='ground' else (640,640);enc,dt,c={'rgb':('rgb8','u1',3),'thermal':('mono16','u2',1),'depth':('32FC1','f4',1)}[m]
        expected=np.full((h,w,c) if c==3 else (h,w),7,dtype=dt);b=expected.astype(np.dtype(dt).newbyteorder('>')).view(np.uint8).reshape(h,-1);pad=np.pad(b,((0,0),(0,4)))
        msg=M(height=h,width=w,encoding=enc,is_bigendian=True,step=pad.shape[1],data=pad.tobytes());assert np.array_equal(decode(key,msg),expected)
    assert common({k:{1:0,2:0} for k in TOPICS})=={1,2};assert not common({'x':{1:0},'y':{2:0}})
    print('SNAPSHOT_DECODER_MATCH_SELFTEST_PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);c=sub.add_parser('capture');c.add_argument('--out',required=True);c.add_argument('--count',type=int,default=1);c.add_argument('--timeout',type=float,default=120)
    i=sub.add_parser('infer');
    for k in ('capture','out','runtime','bundle','aerial-model'):i.add_argument('--'+k,required=True)
    sub.add_parser('self-test');a=p.parse_args()
    if a.cmd=='capture':require(1<=a.count<=20 and 0<a.timeout<=600,'capture limits');capture(a)
    elif a.cmd=='infer':infer(a)
    else:selftest()
