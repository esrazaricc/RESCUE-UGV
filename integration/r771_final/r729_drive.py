"""Single-target experimental Gazebo approach; no hardware mode."""
import argparse, json, math, os, secrets, signal, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import drive70 as d
import controller as ctl
from geometry import read, inspect_path
from registration import rotate
from r70_replan import search
from scipy.ndimage import distance_transform_edt
B=Path(__file__).resolve().parent
STOP=B/'R70_STOP'
MEM=B/'r72_sessions/20261219_220118_545656/r72_review.json'
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def load_inputs():
    import vla_runtime as v
    v.verify_files()
    require(not STOP.exists(),'OPERATOR_STOP')
    require(shutil.disk_usage('/mnt/c').free>=10*1024**3,'HOST_DISK_LOW')
    m=d.load(MEM); r=d.load(B/'r727_routes.json')
    require(m['motion_authorized'] is False and r['motion_authorized'] is False,'SIM_ONLY')
    fit=r['fit']; require(fit['preview_ok'] is True and abs(fit['yaw'])<=2 and np.linalg.norm(fit['offset'])<=.3,'FIT_REVIEW')
    targets={t['target_id']: (rotate(np.array([t['world_xyz'][:2]]),fit['yaw'])[0]+fit['offset']).tolist() for t in m['targets']}
    eligible={x['target_id'] for x in r['targets'] if x['status']=='PATH_OK'} & set(m['priority_candidates'])
    require(bool(eligible),'NO_ELIGIBLE')
    return fit,targets,eligible

def plan_for(tid,seed,targets):
    maps=[read(str(B/(n+'.pgm'))) for n in ('enkaz','reference','test')]
    a,b,c=[np.frombuffer(m,np.uint8).reshape(640,640)[::-1]!=254 for m in maps]
    centers=list(targets.values()); plan,grid=search(a,b|c,seed[:2],targets[tid],centers)
    require(plan is not None,'NO_SAFE_PATH')
    points=plan['points']; goal=points[-1]+[plan['yaw_rad']]
    require(all(inspect_path(points,seed,goal,m)['passed'] for m in maps+[grid]),'MAP_RECHECK')
    corners=[points[0]]; i=0
    while i<len(points)-1:
        j=next(j for j in list(range(min(len(points)-1,i+100),i,-5))+[i+1] if inspect_path([points[i],points[j]],points[i],points[j],grid)['passed'])
        corners.append(points[j]); i=j
    require(inspect_path(corners,seed,goal,grid)['passed'],'CORNER_CHECK')
    segs=[np.linspace(u,v,1+math.ceil(math.dist(u,v)/.025)).tolist() for u,v in zip(corners,corners[1:])]
    free=(distance_transform_edt(~a)>6)&(distance_transform_edt(~(b|c))>3)
    yy,xx=np.indices(a.shape)*.05-15.975
    for x,y in centers: free&=(xx-x)**2+(yy-y)**2>1.30**2
    guard=np.where(free[::-1],254,0).astype('uint8').tobytes(); ctl.allowed=lambda:guard
    data=dict(selected=[tid],target=targets[tid],seed=seed,goal=goal,corners=corners,physical_motion_authorized=False,simulation_only=True,registration_validated=False)
    d.dry(data,segs,guard)
    return data,segs,guard

def child(out):
    import observe,burst,r70_live as live,vla_runtime as v
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    fit,targets,eligible=load_inputs(); burst.select=d.post_only
    detector=d.perception(('ground','aerial')); model=v.Runtime()
    def drive(n,buf,state,folder,yaw):
        pub=n.create_publisher(Twist,'/'+os.environ['R54_SIM_KEY'],1)
        client=n.create_client(Empty,'/request_nomotion_update')
        subs=[]; original=ctl.steer
        try:
            gn,an,g,a=d.capture(n)
            rows=live.candidates(detector.infer('aerial',an,**a,sensor_stamps_ns=dict.fromkeys(a,an)),'aerial',an)
            live.measure(rows,g,a);live.project68(rows,a,'aerial')
            matched={}
            for row in rows:
                if 'warm_xyz' not in row:continue
                xy=rotate(np.array([row['warm_xyz'][:2]]),fit['yaw'])[0]+fit['offset']
                ids=[k for k,p in targets.items() if math.dist(xy,p)<=.4]
                if len(ids)!=1 or ids[0] not in eligible:continue
                k=ids[0]; require(k not in matched,'AMBIGUOUS_LIVE_MATCH'); matched[k]=dict(row,track=k,memory_target_id=k)
            require(len(matched)>=2,'INSUFFICIENT_LIVE_CHOICES')
            cmd='Enkazı keşfet ve kazazede adaylarını incele.'
            inp,slots=live.pack(v,g,a,gn,an,cmd,list(matched.values()))
            y,ms=model.infer(inp); pred=v.decision(y,slots,cmd,'R729_LIVE',ms)
            d.save(out/'decision.json',dict(ground_ns=gn,aerial_ns=an,model=pred,visible_eligible=sorted(matched)))
            require(pred['raw_action']=='VERIFY' and pred['selected_target'],'NO_VERIFY_SELECTION')
            tid=pred['selected_target']['target_id']; require(tid in matched,'UNKNOWN_SELECTION')
            probe=live.probe(v,model,inp,slots,cmd);d.save(out/'order.json',probe)
            require(probe['stable'] and all(t['track']==tid for t in probe['trials']),'UNSTABLE_TARGET')
            print('R729_LIVE_ONNX',tid,'VERIFY',flush=True)
            seed=d.refresh(n,buf,pub,client,state,yaw)
            require(math.dist(seed[:2],state['seed'][:2])<.15,'SEED_DRIFT')
            data,segs,guard=plan_for(tid,seed,targets);d.save(out/'drive.json',data)
            pose=d.refresh(n,buf,pub,client,state,yaw)
            require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
            display=d.panel(data)
            def guided(p,segments,goal,cursor):
                require(not STOP.exists(),'OPERATOR_STOP')
                vel,w,dist=original(p,segments,goal,cursor)
                display.state=dict(phase='GAZEBO '+tid,pose=p,remaining_m=round(dist,2))
                return vel,w,dist
            ctl.steer=guided
            state.update(target=tid,status='HOLD',stop_confirmed=False)
            print('R729_SIM_APPROACH',tid,flush=True)
            ctl.leg(n,buf,state,out,yaw,tid,segs,data['goal'],pub,client,subs)
            require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
            require(sum(r['after_stop'] and r['stamp_ns']>state['stop_ns'] for r in state['frames'])>=3,'POST_STOP_FRAMES_MISSING')
            evidence=d.inspect_stop(out,state,detector)
            d.save(out/'result.json',dict(status='SINGLE_APPROACH_COMPLETE',target_id=tid,stop_confirmed=True,frames=len(state['frames']),ground_evidence=evidence,victim_confirmed=False,physical_motion_authorized=False))
        finally:
            pub.publish(Twist());ctl.steer=original
            for sub in subs:n.destroy_subscription(sub)
    ctl.drive=drive;observe.main(out)

def launch(check_only):
    import run,observe,burst,rclpy,cv_bridge,tf2_ros,yaml
    from ament_index_python.packages import get_package_prefix
    for pkg in ('ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager'):get_package_prefix(pkg)
    fit,targets,eligible=load_inputs()
    seed=list(map(float,(B/'origin.txt').read_text().split()))
    data,segs,guard=plan_for(sorted(eligible)[0],seed,targets)
    require(not STOP.exists(),'R70_STOP exists')
    out=B/'r729_drives'/secrets.token_hex(6)
    out.mkdir(parents=True)
    print('DRIVE_OUTPUT',out,flush=True)
    os.environ.update(GZ_PARTITION='r54_'+secrets.token_hex(12),ROS_DOMAIN_ID=str(40+os.getpid()%55),ROS_LOCALHOST_ONLY='1')
    os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    world=run.prepare(B/'v2.sdf',out)
    key='/'+os.environ['R54_SIM_KEY']
    bridges=yaml.safe_load((out/'bridge.yaml').read_text())
    writes=[b for b in bridges if b.get('direction')!='GZ_TO_ROS']
    require(len(writes)==1 and writes[0]['direction']=='ROS_TO_GZ' and writes[0]['ros_topic_name']==writes[0]['gz_topic_name']==key and writes[0]['ros_type_name']=='geometry_msgs/msg/Twist','BRIDGE_ISOLATION')
    subprocess.run(['gz','sdf','-k',str(world)],timeout=30,check=True)
    (out/'preview.json').write_text(json.dumps(data))
    if check_only:
        print('R729_DRIVE_CHECK_OK')
        return
    jobs={}
    def start(name,*args,visible=False):
        print('START',name,flush=True)
        with (out/(name+'.log')).open('w') as f:
            jobs[name]=subprocess.Popen(list(map(str,args)),stdout=None if visible else f,stderr=None if visible else subprocess.STDOUT,start_new_session=True)
    def wait(name,limit):
        end=time.monotonic()+limit
        while jobs[name].poll() is None:
            require(not STOP.exists(),'OPERATOR_STOP')
            require(time.monotonic()<end,name+'_TIMEOUT')
            for item in ('server','bridge','air','map','amcl','lifecycle'):
                if item in jobs:require(jobs[item].poll() is None,item+' exited')
            time.sleep(.1)
        require(jobs[name].returncode==0,name+' failed '+(out/(name+'.log')).read_text(errors='replace')[-600:])
    def kill(name,sig):
        try:os.killpg(jobs[name].pid,sig)
        except ProcessLookupError:pass
    try:
        start('server','gz','sim','-s','-r',world)
        start('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(out/'bridge.yaml'))
        start('air','ros2','run','ros_gz_bridge','parameter_bridge',*['/aerial/'+k+'@sensor_msgs/msg/Image[gz.msgs.Image' for k in ('rgb','thermal','depth')],'--ros-args','-r','__node:=r70_air')
        start('sensors',sys.executable,'ready.py','sensors')
        wait('sensors',70)
        start('gui','gz','sim','-g')
        start('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
        start('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
        start('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r70_manager','-p','autostart:=true','-p','use_sim_time:=true','-p',"node_names:=['map_server','amcl']")
        start('map_ready',sys.executable,'ready.py','map')
        wait('map_ready',70)
        start('drive',sys.executable,'-u','-c',
              "from r729_drive import child,Path,sys; child(Path(sys.argv[1]))",out,visible=True)
        wait('drive',850)
        result=d.load(out/'result.json')
        require(result['stop_confirmed'] and result['frames']>0,'INCOMPLETE_CAPTURE')
        print('R729_SIM_DONE',result,flush=True)
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            for k in jobs:kill(k,sig)
            until=time.monotonic()+3
            while time.monotonic()<until and any(p.poll() is None for p in jobs.values()):time.sleep(.05)
            if all(p.poll() is not None for p in jobs.values()):break
        print('LOGS',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gazebo',action='store_true');args=p.parse_args()
    os.chdir(B);launch(not args.gazebo)
