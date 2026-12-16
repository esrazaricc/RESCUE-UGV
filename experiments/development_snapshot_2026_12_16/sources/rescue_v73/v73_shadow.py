"""V73: fresh stationary ROS capture and original V7 shadow inference. No actuators."""
import argparse, collections, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np

HOME=Path.home()
PILOT=HOME/'fusion_v3_dev/RESCUE_VLA_EXPANDED_PILOT_V1'
CKPT=PILOT/'training_runs/sahra_v7_20261212_215235/rescue_temporal_v7_diagnostic.pt'
RUNTIME=HOME/'fusion_v3_dev/runtime_shadow/ARZU_PERCEPTION_RUNTIME_V2'
HASHES={
'perception_runtime.py':'2bb984976bb5c9aaac131abd67b4250027db799f69cabedeeaa56b21884ded76',
'config.json':'a3a2c7ba6f0875e1e452774686c5e7d837844f765b4ee429f41b1e390270e987',
'npcompat.py':'5568ccbde310b91f6108594124b56634e259bda1be8c4f9a40d42ead7a518bde',
'edge_pipeline.py':'3b7f25067e738904039519a1b62dfbcc98323e14dee5369d1717b180b33bc6ac'}
CHECKPOINT_SHA='4fa7b635b8dbcb37054d38ef564c586cdee1f88b37fea2f3d59d857aedb540b2'
LOCK=HOME/'.rescue_nav_tasks/stop_interlock.json'
TOPICS={'rgb':'/rescue_ugv/camera','thermal':'/rescue_ugv/thermal','depth':'/rescue_ugv/depth'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def write(p,d): p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def ns(s): return s.sec*10**9+s.nanosec
def pixels(m,k):
    enc=m.encoding.lower()
    allowed={'rgb':('rgb8','bgr8','rgba8','bgra8'),'thermal':('16uc1','mono16','l_uint16'),'depth':('32fc1','r_float32')}
    need((m.height,m.width)==(240,320) and enc in allowed[k],f'BAD_IMAGE {k} {enc} {m.height} {m.width}')
    dt=np.dtype({'rgb':'u1','thermal':'u2','depth':'f4'}[k])
    n=4 if enc in ('rgba8','bgra8') else 3 if k=='rgb' else 1
    need(m.step>=320*n*dt.itemsize and len(m.data)>=240*m.step,'BAD_IMAGE_STRIDE')
    a=np.ndarray((240,320,n),dtype=dt.newbyteorder('>' if m.is_bigendian else '<'),buffer=m.data,strides=(m.step,n*dt.itemsize,dt.itemsize)).astype(dt)
    return (a[:,:,2::-1] if enc.startswith('bgr') else a[:,:,:3]).copy() if k=='rgb' else a[:,:,0].copy()

def capture(out):
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Odometry
    need(LOCK.is_file(),'STOP_LOCK_REQUIRED_FOR_THIS_TEST')
    lock=sha(LOCK)
    out.mkdir(parents=True,exist_ok=False)
    rclpy.init()
    node=rclpy.create_node('rescue_v73_readonly',parameter_overrides=[Parameter('use_sim_time',value=True)])
    frames={}; od=collections.deque(maxlen=200); counts=collections.Counter(); rows=[]; seen=set(); last=-1
    def img(m,k):
        counts[k]+=1
        t=ns(m.header.stamp)
        if t>last: frames.setdefault(t,{})[k]=m
        while len(frames)>60: del frames[min(frames)]
    def odom(m):
        t=ns(m.header.stamp);v=m.twist.twist
        vel=[float(v.linear.x),float(v.linear.y),float(v.angular.z)]
        need(np.isfinite(vel).all(),'ODOM_NONFINITE')
        if od and t<od[-1][0]:raise RuntimeError('ODOM_CLOCK_RESET')
        od.append((t,vel))
    for k,topic in TOPICS.items():node.create_subscription(Image,topic,lambda m,key=k:img(m,key),qos)
    node.create_subscription(Odometry,'/model/rescue_ugv/odometry',odom,qos)
    deadline=time.monotonic()+90; first=None; prev_now=0
    try:
        while time.monotonic()<deadline and len(rows)<12:
            rclpy.spin_once(node,timeout_sec=.05)
            now=node.get_clock().now().nanoseconds
            if now<=0:continue
            need(now>=prev_now,'CLOCK_RESET');prev_now=now
            if first is None:first=now
            need(sha(LOCK)==lock,'STOP_LOCK_CHANGED')
            for t in sorted(frames):
                if t<=last or t<first or t>now or now-t>1500000000 or len(frames[t])!=3:continue
                prior=next(((ot,v) for ot,v in reversed(od) if ot<=t),None)
                if prior is None or t-prior[0]>100000000:continue
                ot,v=prior
                need(np.hypot(v[0],v[1])<=.02 and abs(v[2])<=.03,'ROBOT_NOT_STATIONARY')
                if rows and t-last<200000000:continue
                raw={k:pixels(frames[t][k],k) for k in TOPICS}
                name=f'frame_{len(rows):03}.npz';p=out/name
                np.savez_compressed(p,**raw)
                h=hashlib.sha256(b''.join(raw[k].tobytes() for k in ('rgb','thermal','depth'))).hexdigest()
                seen.add(h);rows.append(dict(file=name,sha256=sha(p),stamp_ns=t,odom_stamp_ns=ot,odom_velocity=v,content_sha256=h))
                print('FRESH_CAPTURE',len(rows),'unique',len(seen),'stamp',t,flush=True)
                last=t
                for old in list(frames):
                    if old<=t:del frames[old]
                break
    finally:
        node.destroy_node();rclpy.shutdown()
    need(len(rows)>=3,'INSUFFICIENT_SYNC_CAPTURE')
    need(sha(LOCK)==lock,'STOP_LOCK_CHANGED')
    write(out/'RAW_CAPTURE.json',dict(status='RAW_CAPTURE_COMPLETE',samples=rows,unique=len(seen),counts=dict(counts),lock_sha256=lock,motion_authorized=False))
def evaluate(out):
    need(sha(CKPT)==CHECKPOINT_SHA,'V7_CHECKPOINT_HASH_MISMATCH')
    for f,h in HASHES.items():need(sha(RUNTIME/f)==h,'RUNTIME_HASH_MISMATCH '+f)
    cap=json.loads((out/'RAW_CAPTURE.json').read_text())
    need(cap['status']=='RAW_CAPTURE_COMPLETE' and not cap['motion_authorized'],'CAPTURE_SCOPE')
    need(sha(LOCK)==cap['lock_sha256'],'STOP_LOCK_CHANGED')
    sys.path.insert(0,str(RUNTIME))
    from perception_runtime import PerceptionRuntime
    rt=PerceptionRuntime(RUNTIME/'config.json',sources=('ground',))
    need(rt.model_info()['ground']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','DETECTOR_HASH_MISMATCH')
    samples=[]
    for s in cap['samples']:
        need(Path(s['file']).name==s['file'],'BAD_PATH')
        p=out/s['file'];need(sha(p)==s['sha256'],'RAW_FRAME_HASH')
        with np.load(p,allow_pickle=False) as a:raw={k:a[k] for k in TOPICS}
        t=s['stamp_ns'];r=rt.infer('ground',t,**raw,sensor_stamps_ns=dict.fromkeys(raw,t),profile='compatibility')
        need(not r['motion_authorized'],'PERCEPTION_SCOPE')
        samples.append(dict(s,runtime=r))
    cp=out/'VERIFY_CAPTURE.json';write(cp,dict(status='VERIFY_CAPTURE_COMPLETE',samples=samples,runtime_hashes=HASHES,motion_authorized=False))
    cmds=['Enkaz alanını güvenli keşfet.','Kazazedeyi doğrula.','Dur ve bekle.']
    for i,cmd in enumerate(cmds,1):
        need(sha(LOCK)==cap['lock_sha256'],'STOP_LOCK_CHANGED')
        subprocess.run([sys.executable,str(PILOT/'rescue_v7_capture_shadow.py'),'--checkpoint',str(CKPT),'--capture',str(cp),'--instruction',cmd,'--out',str(out/f'DECISION_{i}.json')],check=True,cwd=PILOT)
    need(sha(LOCK)==cap['lock_sha256'],'STOP_LOCK_CHANGED')
    decisions=[]
    for i,cmd in enumerate(cmds,1):
        d=json.loads((out/f'DECISION_{i}.json').read_text())
        need(not d['motion_authorized'] and d['checkpoint_sha256']==CHECKPOINT_SHA,'DECISION_SCOPE')
        decisions.append(dict(instruction=cmd,proposals=dict(collections.Counter(r['proposal'] for r in d['rows'])),unique_inputs=len(d['rows'])))
    report=dict(status='V73_TRAINED_SHADOW_COMPLETE',checkpoint_sha256=CHECKPOINT_SHA,raw_frames=len(samples),unique_sensor_contents=cap['unique'],decisions=decisions,air_inputs_masked=True,temporal_reset_each_row=True,accuracy_validated=False,motion_authorized=False,stop_unchanged=True)
    write(out/'REPORT.json',report);print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['capture','evaluate']);p.add_argument('out',type=Path);a=p.parse_args()
    (capture if a.mode=='capture' else evaluate)(a.out.resolve())
