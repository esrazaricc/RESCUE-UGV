"""Read-only expert episode recorder. Never sends motion, goals or simulator state changes."""
import argparse, collections, json, math, pathlib, queue, threading, time
import numpy as np
from PIL import Image as PILImage
ACTIONS=('EXPLORE_REGION','TURN_LEFT','TURN_RIGHT','VERIFY_VICTIM','APPROACH_VICTIM','REPORT_VICTIM','STOP','CHANGE_VIEWPOINT')
INSTRUCTION='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
TOPICS={'rgb':'/rescue_ugv/camera','depth':'/rescue_ugv/depth','lidar':'/rescue_ugv/scan','odom':'/model/rescue_ugv/odometry'}
FRAMES={'rgb':'rescue_ugv/chassis/front_camera','depth':'rescue_ugv/chassis/victim_depth_camera','odom':'rescue_ugv/odom'}
def stamp(m):return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def relative(p,o):
    x,y,a,v,w=p;ox,oy,oa,_,_=o; dx,dy=x-ox,y-oy
    return [math.cos(oa)*dx+math.sin(oa)*dy,-math.sin(oa)*dx+math.cos(oa)*dy,wrap(a-oa),v,w]
def pose(m):
    p=m.pose.pose.position;q=m.pose.pose.orientation;v=m.twist.twist
    if m.child_frame_id!='rescue_ugv/chassis':raise ValueError('odom child frame')
    a=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));r=[p.x,p.y,a,v.linear.x,v.angular.z]
    if not np.isfinite(r).all():raise ValueError('odom nonfinite')
    return r

def decode(m):
    formats={'rgb8':('u1',3),'bgr8':('u1',3),'32FC1':('f4',1)}
    if m.encoding not in formats:raise ValueError('encoding '+m.encoding)
    dt,n=formats[m.encoding];dt=np.dtype(dt).newbyteorder('>' if m.is_bigendian else '<');width=m.width*n*dt.itemsize
    if m.height<=0 or m.width<=0 or m.step<width or len(m.data)<m.height*m.step:raise ValueError('image layout')
    a=np.frombuffer(bytes(m.data),np.uint8)[:m.height*m.step].reshape(m.height,m.step)[:,:width].copy().view(dt).reshape(m.height,m.width,n).astype(dt.newbyteorder('='),copy=False)
    if m.encoding=='bgr8':return a[:,:,::-1].copy()
    return a[:,:,0] if n==1 else a

def match(buffers,now,after):
    # No receive-time substitutions. Nearest timestamp per stream, then enforce joint spread.
    for tr,r in reversed(buffers['rgb']):
        if tr<=after or not 0<=now-tr<=600_000_000:continue
        selected={'rgb':(tr,r)}
        for k in ('depth','lidar','odom'):
            candidates=[(t,m) for t,m in buffers[k] if after<t<=now and now-t<=600_000_000]
            if not candidates:break
            selected[k]=min(candidates,key=lambda p:abs(p[0]-tr))
        if len(selected)!=4:continue
        ts=[t for t,m in selected.values()]
        if max(ts)-min(ts)<=120_000_000 and selected['depth'][0]==tr:return selected
    return None

def write_json(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--layout',required=True);p.add_argument('--timeout',type=float,default=40);a=p.parse_args();out=pathlib.Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,LaserScan
    from nav_msgs.msg import Odometry
    rclpy.init();node=Node('rescue_expert_readonly',parameter_overrides=[Parameter('use_sim_time',Parameter.Type.BOOL,True)])
    buffers={k:collections.deque(maxlen=48) for k in TOPICS};counts=collections.Counter();errors=collections.Counter();subs=[];last_clock=0;origin=None;pending=None
    e={'schema':'RESCUE_EPISODE_V1','episode_id':out.name,'layout_id':a.layout,'split':'train','instruction':INSTRUCTION,'outcome':None,'steps':[],'review_required':True,'depth_alignment_status':'unverified: equal resolution/timestamp do not establish pixel alignment','source':'human/existing expert external execution; recorder read-only'}
    def save():write_json(out/'episode_draft.json',e);write_json(out/'RECORDER_STATUS.json',{'counts':dict(counts),'errors':dict(errors),'completed_steps':len(e['steps']),'pending':pending,'no_motion_interfaces':True,'training_eligible':False})
    def cb(k,m):
        t=stamp(m);counts[k]+=1
        if t<=0 or (k in FRAMES and m.header.frame_id!=FRAMES[k]):errors[k+'_stamp_or_frame']+=1;return
        if buffers[k] and t<=buffers[k][-1][0]:return
        buffers[k].append((t,m))
    for k,typ in [('rgb',Image),('depth',Image),('lidar',LaserScan),('odom',Odometry)]:subs.append(node.create_subscription(typ,TOPICS[k],lambda m,k=k:cb(k,m),qos_profile_sensor_data))
    def tick():
        nonlocal last_clock
        rclpy.spin_once(node,timeout_sec=.05);now=node.get_clock().now().nanoseconds
        if now<last_clock:raise RuntimeError('Simulation clock reset; close episode')
        last_clock=now;return now
    def ask(prompt):
        q=queue.Queue()
        def reader():
            try:q.put((True,input(prompt)))
            except BaseException as exc:q.put((False,exc))
        threading.Thread(target=reader,daemon=True).start()
        while q.empty():tick()
        ok,value=q.get()
        if not ok:raise value
        return value.strip()
    def capture(after):
        deadline=time.monotonic()+a.timeout
        while time.monotonic()<deadline:
            now=tick();s=match(buffers,now,after)
            if s:
                po=pose(s['odom'][1]);r=decode(s['rgb'][1]);d=decode(s['depth'][1]);scan=s['lidar'][1]
                if r.ndim!=3 or r.dtype!=np.uint8 or d.ndim!=2 or d.dtype!=np.float32 or d.shape!=r.shape[:2]:raise ValueError('RGB/depth incompatible')
                if not np.isfinite(d[d>0]).any():raise ValueError('depth no valid sample')
                if not scan.header.frame_id or not len(scan.ranges) or not np.isfinite([scan.angle_min,scan.angle_increment,scan.range_min,scan.range_max]).all() or scan.angle_increment==0 or scan.range_max<=scan.range_min:raise ValueError('scan metadata')
                if abs(po[3])>.02 or abs(po[4])>.03:continue
                return s,po,r,d,scan
        raise TimeoutError('No stationary synchronized RGB/depth/LiDAR/odom sample; '+str(dict(counts)))
    def stopped(after):
        deadline=time.monotonic()+a.timeout;first=None;last=-1;anchor=None
        while time.monotonic()<deadline:
            now=tick()
            if not buffers['odom']:continue
            t,m=buffers['odom'][-1]
            if t<=max(after,last) or not 0<=now-t<=600_000_000:continue
            gap=t-last;last=t;po=pose(m)
            if abs(po[3])>.02 or abs(po[4])>.03:first=None;anchor=None;continue
            if first is None or gap>200_000_000 or math.hypot(po[0]-anchor[0],po[1]-anchor[1])>.02 or abs(wrap(po[2]-anchor[2]))>.03:first=t;anchor=po
            if t-first>=500_000_000:return t,po
        raise TimeoutError('No measured stationary odometry interval after action')
    try:
        print('READ_ONLY: only record actions actually executed by existing approved controller. No new movement commands here.',flush=True);save()
        while True:
            cmd=ask('\nAction (0-7), f=finish, q=abort: '+str(list(enumerate(ACTIONS)))+'\n> ')
            if cmd=='q':e['outcome']='aborted';break
            if cmd=='f':
                x=ask('Actual episode outcome success/failure/aborted: ')
                if x not in ('success','failure','aborted'):continue
                e['outcome']=x;e['outcome_evidence']=ask('Measured outcome / report reference: ');break
            if cmd not in tuple(map(str,range(len(ACTIONS)))):continue
            action=ACTIONS[int(cmd)];after=max(last_clock,e['steps'][-1]['action_end_ns'] if e['steps'] else 0)
            s,po,r,d,scan=capture(after)
            if origin is None:origin=po
            i=len(e['steps']);name=f'{i:06d}'
            for k in ('rgb','depth','lidar'):(out/k).mkdir(exist_ok=True)
            PILImage.fromarray(r).save(out/'rgb'/f'{name}.png');np.save(out/'depth'/f'{name}.npy',d,allow_pickle=False);np.savez_compressed(out/'lidar'/f'{name}.npz',ranges=np.asarray(scan.ranges),angle_min=scan.angle_min,angle_increment=scan.angle_increment,range_min=scan.range_min,range_max=scan.range_max)
            start=tick()
            if start-min(t for t,m in s.values())>600_000_000:raise RuntimeError('Pre-action observation stale after saving; restart draft')
            pending={'action':action,'start_ns':start,'step':i};save();print('ACTION_MARKED',action,start,'Execute externally only if approved/safe; recorder sends nothing.',flush=True)
            result=ask('After external action has ended: success/failure/cancelled/no_motion (q=abort): ')
            if result not in ('success','failure','cancelled','no_motion'):e['outcome']='aborted';break
            end,post=stopped(start);evidence=ask('Actual action result evidence (controller log/result, measured observation): ')
            row={'step':i,'rgb':f'rgb/{name}.png','depth':f'depth/{name}.npy','depth_unit':'m','depth_aligned_to_rgb':False,'lidar':f'lidar/{name}.npz','odom':relative(po,origin),'odom_frame':'episode_relative','aerial':None,'thermal':None,'stamps_ns':{k:t for k,(t,m) in s.items()},'sensor_frames':{k:m.header.frame_id for k,(t,m) in s.items()},'expert_action':action,'expert_approved':False,'action_start_ns':start,'action_end_ns':end,'action_result':result,'action_result_evidence':evidence,'post_action_odom':relative(post,origin),'timing_note':'operator start marker before external execution; end is measured stationary odometry, not controller timestamp'}
            e['steps'].append(row);pending=None;save();print('STEP_SAVED',i,action,result,flush=True)
    except (KeyboardInterrupt,EOFError,Exception) as ex:
        e['outcome']='aborted';e['error']=repr(ex);print('RECORDER_STOP',repr(ex),flush=True)
    finally:save();node.destroy_node();rclpy.shutdown()
    print('DRAFT_SAVED',out,'NO_MOTION_COMMANDS NO_TRAINING',flush=True)
if __name__=='__main__':main()
