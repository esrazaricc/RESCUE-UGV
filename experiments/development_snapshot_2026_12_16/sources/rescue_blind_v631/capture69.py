"""Fresh observation + read-only exploration plan. No movement or STOP modifications."""
import json,math,time,zipfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from search63 import ROOT, xyz, quat, pixels, ns, TrackedGroundRuntime, stable, observations
from verify68 import evaluate,rows

def capture69(run):
    import rclpy
    from rclpy.time import Time
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data as qos,QoSProfile,DurabilityPolicy
    from nav_msgs.msg import OccupancyGrid,Odometry
    from sensor_msgs.msg import Image
    from tf2_ros import Buffer,TransformListener,TransformException
    from collections import deque,Counter
    tr=TrackedGroundRuntime(ROOT/'tracking_config.json')
    rclpy.init()
    node=rclpy.create_node('rescue_plan_v69',parameter_overrides=[Parameter('use_sim_time',value=True)])
    buf=Buffer()
    listener=TransformListener(buf,node)
    maps=deque(maxlen=1)
    frames={}
    counts=Counter()
    odom=[]
    hits=[]
    last=0
    last_wall=0
    recent=deque(maxlen=8)
    window=deque(maxlen=8)
    def image(m,k):
        counts[k]+=1
        t=ns(m.header.stamp)
        if t>last:frames.setdefault(t,{})[k]=m
        while len(frames)>30:del frames[min(frames)]
    def od(m):
        p=m.pose.pose
        row=[ns(m.header.stamp),m.header.frame_id,m.child_frame_id,xyz(p.position),quat(p.orientation)]
        if odom and row[0]<odom[-1][0]:raise RuntimeError('CLOCK_RESET')
        if not odom or row[0]>odom[-1][0]:
            accepted,why=tr.add_odometry(*row)
            if not accepted:raise RuntimeError((why,row[1:3]))
            odom.append(row)
    node.create_subscription(OccupancyGrid,'/map',lambda msg: maps.append(msg),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Odometry,'/model/rescue_ugv/odometry',od,qos)
    for k,s in [('rgb','camera'),('thermal','thermal'),('depth','depth')]:
        node.create_subscription(Image,'/rescue_ugv/'+s,lambda m,key=k:image(m,key),qos)
    def emit(status,**kw):
        d=dict(status=status,frames=counts['processed'],stamp_ns=last,**kw)
        print(json.dumps(d,ensure_ascii=False),flush=True)
        with (run/'events.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
    def tick():
        nonlocal last,last_wall
        rclpy.spin_once(node,timeout_sec=.02)
        if not odom:return
        for t in sorted(frames,reverse=True):
            if len(frames[t])!=3 or t>odom[-1][0] or t<odom[0][0]:continue
            if abs(node.get_clock().now().nanoseconds-t)>1500000000:continue
            try:tf=buf.lookup_transform('map','rescue_ugv/odom',Time(nanoseconds=t)).transform
            except TransformException:continue
            if tr.tracker.poses.lookup(t)[0] is None:continue
            tr.add_transform(t,'map','rescue_ugv/odom',xyz(tf.translation),quat(tf.rotation))
            try:
                ch=buf.lookup_transform('map','rescue_ugv/chassis',Time(nanoseconds=t)).transform
                yaw=float(Rotation.from_quat(quat(ch.rotation)).as_euler('xyz')[2])
                window.append((t,dict(translation=xyz(tf.translation),quat=quat(tf.rotation)),[*xyz(ch.translation)[:2],yaw]))
            except TransformException:window.clear()
            a={k:pixels(m,k) for k,m in frames[t].items()}
            out=tr.step(t,**a,sensor_stamps_ns=dict.fromkeys(a,t))
            last=t
            last_wall=time.monotonic()
            for old in list(frames):
                if old<=t:del frames[old]
            counts['processed']+=1
            found=observations(out)
            hits.extend(found)
            recent.append(bool(out['candidate_count'] or found))
            if counts['processed'] <= 3:
                np.savez_compressed(run/f'v6_{t:020}.npz',stamp_ns=t,**a)
            with (run/'tracks.jsonl').open('a') as f:
                f.write(json.dumps(dict(stamp_ns=t,duplicate=out['tracking']['duplicate_frame'],candidates=out['candidate_count'],targets=out['targets'],map_odom=[xyz(tf.translation),quat(tf.rotation)]))+'\n')
            if found:emit('VERIFY',observations=found)
            break
    try:
        deadline=time.monotonic()+90
        cutoff=None
        while time.monotonic()<deadline:
            tick()
            if cutoff is None and last>0 and maps and len(window)==8 and stable(window):
                cutoff=last
                emit('FRESH_STABLE_SENSOR_WINDOW',cutoff_ns=cutoff)
            if cutoff is not None and last-cutoff>=8_000_000_000:
                break
        if cutoff is None or last-cutoff<8_000_000_000:
            raise RuntimeError(f'LIVE_SENSOR_OR_TF_TIMEOUT {counts} map={len(maps)}')
        now=node.get_clock().now().nanoseconds
        report=evaluate(rows(run/'tracks.jsonl'),cutoff,now)
        report.update(sensor_counts=dict(counts), stable_stationary_window=stable(window),live_session_only=True,
                      old_stop_lock_present=(Path.home()/'.rescue_nav_tasks/stop_interlock.json').exists(),
                      motion_authorized=False)
        (run/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
        from plan69 import preflight
        preflight(ROOT,run,node,buf,maps,tick,lambda:last,lambda:bool(hits),recent,window)
    finally:
        (run/'v6_odom.json').write_text(json.dumps(odom))
        node.destroy_node()
        rclpy.try_shutdown()

if __name__=='__main__':
    import sys
    if len(sys.argv)!=1:raise SystemExit('READ_ONLY: no arguments supported')
    run=ROOT/'runs'/time.strftime('plan69_%Y%m%d_%H%M%S');run.mkdir(parents=True)
    try:capture69(run)
    finally:
        out=Path('/mnt/c/Users/Esra/Downloads')/('V69_'+run.name+'.zip')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in run.iterdir():
                if f.is_file():z.write(f,f.name)
        print('TESHIS',out,flush=True)
