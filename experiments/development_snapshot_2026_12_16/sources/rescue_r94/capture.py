import os,sys,time,json,hashlib,tempfile,subprocess,select,shutil
from pathlib import Path
from collections import deque,Counter
import numpy as np
MS=1000000
topics=dict(rgb='/rescue_ugv/camera',thermal='/rescue_ugv/thermal',depth='/rescue_ugv/depth',
            lidar='/rescue_ugv/scan',odom='/model/rescue_ugv/odometry')
def stamp(t):return t.sec*1000000000+t.nanosec
def image(k,msg):
    enc=msg.encoding.lower()
    dt,n={'rgb8':('u1',3),'bgr8':('u1',3),'rgba8':('u1',4),'bgra8':('u1',4),
          '16uc1':('u2',1),'mono16':('u2',1),'32fc1':('f4',1)}[enc]
    if (msg.height,msg.width)!=(240,320) or dt!={'rgb':'u1','thermal':'u2','depth':'f4'}[k]:
        raise ValueError((k,enc,msg.height,msg.width))
    d=np.dtype(('>' if msg.is_bigendian else '<')+dt)
    if msg.step<320*n*d.itemsize:raise ValueError('short step')
    a=np.ndarray((240,320,n),dtype=d,buffer=msg.data,strides=(msg.step,n*d.itemsize,d.itemsize))
    a=a[:,:,0] if n==1 else a[:,:,:3]
    if enc.startswith('bgr'):a=a[:,:,::-1]
    return np.ascontiguousarray(a,dtype=dt)

def match(buf,last,clock):
    # Search newest complete time window, never recycle an input.
    valid={k:[t for t,_ in q if t>last[k] and 0<=clock-t<=1000*MS] for k,q in buf.items()}
    if not all(valid.values()):return None
    low=min(max(a) for a in valid.values())
    ts={k:max((t for t in a if t<=low+100*MS),default=-1) for k,a in valid.items()}
    if min(ts.values())<low:return None
    return ts

def lock():
    path=Path.home()/'.rescue_nav_tasks/stop_interlock.json'
    try:return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:return None

def reply(proc):
    if not select.select([proc.stdout],[],[],20)[0]:raise TimeoutError('WORKER_TIMEOUT')
    s=proc.stdout.readline().strip()
    if not s:raise RuntimeError('WORKER_EXIT')
    return s

def run(out,proc,tmp,stats):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import Image,LaserScan
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    rclpy.init(args=[])
    node=rclpy.create_node('r94_sensor_observer',enable_rosout=False,start_parameter_services=False)
    buf={k:deque(maxlen=24) for k in topics}
    counts=Counter()
    stats.update(received=counts,topics=topics,formats={})
    now=0
    def tick(msg):
        nonlocal now
        t=stamp(msg.clock)
        if t<now:raise RuntimeError('CLOCK_RESET')
        now=t
        counts['clock']+=1
    def callback(k):
        def receive(msg):
            counts[k]+=1
            t=stamp(msg.header.stamp)
            if k=='odom':
                v=msg.twist.twist
                speed=np.array([v.linear.x,v.linear.y,v.angular.z])
                if not np.isfinite(speed).all() or np.hypot(*speed[:2])>.02 or abs(speed[2])>.03:
                    raise RuntimeError('STATIONARY_TEST_ABORT')
            if k in ('rgb','depth','thermal'):stats['formats'][k]=[msg.encoding,msg.width,msg.height]
            if t>0:buf[k].append((t,msg))
        return receive
    node.create_subscription(Clock,'/clock',tick,qos)
    for k,name in topics.items():
        node.create_subscription(dict(lidar=LaserScan,odom=Odometry).get(k,Image),name,callback(k),qos)
    initial=lock()
    stats.update(lock_sha256=initial)
    print('SHADOW ONLY | STOP kilidi',initial is not None,flush=True)
    last=Counter()
    start=progress=report=time.monotonic()
    first=None
    seen=set()
    saved=set()
    file=tmp/'frame.npz'
    try:
        with (out/'frames.jsonl').open('w') as log:
            while stats['n']<30:
                rclpy.spin_once(node,timeout_sec=.1)
                wall=time.monotonic()
                if lock()!=initial:raise RuntimeError('LOCK_CHANGED')
                if wall-report>5:
                    print('Akış',dict(counts),'eşleşen',stats['n'],flush=True)
                    report=wall
                if wall-start>100 or wall-progress>(15 if stats['n'] else 35):
                    raise TimeoutError('NO_FRESH_SYNC '+str({k:q[-1][0] if q else None for k,q in buf.items()})+' clock='+str(now))
                if not now:continue
                if first is None:first=now
                if now-first<1000*MS:continue
                ts=match(buf,last,now)
                if not ts or ts['depth']-last['depth']<200*MS:continue
                msgs={k:next(m for t,m in reversed(buf[k]) if t==ts[k]) for k in topics}
                imgs={k:image(k,msgs[k]) for k in ('rgb','depth','thermal')}
                scan=msgs['lidar']
                geo=[scan.angle_min,scan.angle_increment,scan.range_min,scan.range_max]
                if not np.isfinite(geo).all() or not geo[1] or geo[2]>=geo[3]:raise ValueError('SCAN_GEOMETRY')
                np.savez(file,**imgs,lidar=np.array(scan.ranges,np.float32),geometry=geo,
                         times=[ts['depth'],ts['lidar']],locked=initial is not None)
                proc.stdin.write(str(file)+'\n')
                proc.stdin.flush()
                row=json.loads(reply(proc))
                if lock()!=initial:raise RuntimeError('LOCK_CHANGED')
                h=hashlib.sha256(imgs['rgb']).hexdigest()
                row.update(stamps=ts,clock=now,span_ms=(max(ts.values())-min(ts.values()))/MS,
                           rgb_hash=h,repeat=h in seen,thermal_range=[int(f(imgs['thermal'])) for f in (np.min,np.max)])
                seen.add(h)
                state=row['change']
                if state not in saved:
                    shutil.copyfile(file,out/(state+'.npz'))
                    saved.add(state)
                stats['n']+=1
                stats['unique_rgb']=len(seen)
                for k in ('shadow','change','reason'):stats[k][row[k]]+=1
                log.write(json.dumps(row)+'\n')
                log.flush()
                print(stats['n'],row['r9'],state,row['shadow'],row['reason'],row['current_m'],flush=True)
                last=ts
                progress=time.monotonic()
        if stats['change']['UNKNOWN']:raise RuntimeError('INVALID_SENSOR_REGION')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__=='__main__':
    out=Path(sys.argv[1])
    stats=dict(n=0,motion_authorized=False,shadow=Counter(),change=Counter(),reason=Counter(),status='INCOMPLETE')
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p=subprocess.Popen([sys.argv[2],'-Bu','worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                if reply(p)!='READY':raise RuntimeError('WORKER_START')
                run(out,p,Path(tmp),stats)
                stats['status']='CAPTURE_COMPLETE'
            finally:
                p.stdin.close()
                try:p.wait(4)
                except subprocess.TimeoutExpired:p.kill();p.wait()
    except BaseException as e:
        stats['error']=repr(e)
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(stats,indent=2))
        print(stats)
