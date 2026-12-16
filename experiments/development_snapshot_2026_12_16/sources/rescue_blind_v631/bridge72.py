"""Passive frontier candidate -> existing plan-only Supervisor. Never sends movement goals."""
import json, math, time, zipfile
from pathlib import Path


def select_marker(msg):
    hits=[]
    for m in msg.markers:
        c=m.color; p=m.pose.position
        # Pinned README: optimized_frontiers white sphere = first selected target.
        if (m.action==0 and m.type==2 and m.header.frame_id=='map'
                and min(c.r,c.g,c.b)>=.95 and c.a>0
                and all(math.isfinite(v) for v in (p.x,p.y,p.z))):
            hits.append(dict(x=float(p.x),y=float(p.y),ns=m.ns,id=m.id,
                             stamp_ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec))
    if len(hits)!=1:
        return None
    return hits[0]


def main():
    import capture69, plan69
    from visualization_msgs.msg import MarkerArray
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    root=capture69.ROOT
    run=root/'runs'/time.strftime('bridge72_%Y%m%d_%H%M%S');run.mkdir(parents=True)
    lock=Path.home()/'.rescue_nav_tasks/stop_interlock.json'
    before=lock.read_bytes() if lock.exists() else None
    original=plan69.preflight
    oldrank=plan69.rank
    def preflight(root,run,node,buf,maps,tick,last_value,observed,recent,window):
        received=[]
        def cb(msg):
            selected=select_marker(msg)
            if selected is not None:
                received.append((selected,node.get_clock().now().nanoseconds))
        sub=node.create_subscription(MarkerArray,'/explore/debug/optimized_frontiers',cb,
            QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT))
        try:
            end=time.monotonic()+20
            while not received and time.monotonic()<end:tick()
            if not received:raise RuntimeError('NO_UNIQUE_WHITE_TARGET_MARKER')
            def rank(a,m,cm):
                selected,receipt=received[-1]
                now=node.get_clock().now().nanoseconds
                if not 0<=now-receipt<=5*10**9:raise RuntimeError('OBSERVER_TARGET_STALE')
                stamp=selected['stamp_ns']
                if stamp and not 0<=now-stamp<=5*10**9:raise RuntimeError('OBSERVER_HEADER_STALE')
                p=m['map_chassis_xyz']; q=m['map_chassis_quat']
                yaw=math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
                dx=selected['x']-p[0];dy=selected['y']-p[1]
                if math.hypot(dx,dy)<.1:raise RuntimeError('TARGET_TOO_CLOSE')
                goal=[selected['x'],selected['y'],math.atan2(dy,dx)]
                evidence=dict(source='OPEN_SOURCE_OBSERVER_WHITE_SPHERE',marker=selected,
                              receipt_ns=receipt,goal=goal,frame='map',motion_authorized=False)
                (run/'FRONTIER72.json').write_text(json.dumps(evidence,indent=2))
                print('OPEN_SOURCE_TARGET72',json.dumps(evidence),flush=True)
                return [p[0],p[1],yaw],[goal],{'source':'observer','selected':1},'OPEN_SOURCE_SHADOW'
            plan69.rank=rank
            return original(root,run,node,buf,maps,tick,last_value,observed,recent,window)
        finally:
            plan69.rank=oldrank
            node.destroy_subscription(sub)
    plan69.preflight=preflight
    try:
        capture69.capture69(run)
    finally:
        plan69.preflight=original
        after=lock.read_bytes() if lock.exists() else None
        stop=dict(stop_unchanged=before==after,motion_authorized=False)
        (run/'LOCK72.json').write_text(json.dumps(stop,indent=2))
        print('LOCK72',json.dumps(stop),flush=True)
        if before:
            task=json.loads(before).get('task_id','')
            if task and '/' not in task and '..' not in task:
                p=lock.parent/(task+'.json')
                if p.is_file(): (run/'previous_stop_task.json').write_bytes(p.read_bytes())
            (run/'stop_interlock_before.json').write_bytes(before)
        out=Path('/mnt/c/Users/Esra/Downloads')/('V72_'+run.name+'.zip')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in run.iterdir():
                if f.is_file():z.write(f,f.name)
        print('TESHIS',out,flush=True)
        if before!=after:raise RuntimeError('STOP_LOCK_CHANGED')

if __name__=='__main__':main()
