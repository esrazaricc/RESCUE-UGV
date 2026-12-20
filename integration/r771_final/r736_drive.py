"""Single-target experimental Gazebo approach; no hardware mode."""
import argparse, json, math, os, secrets, signal, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import drive734 as d
import controller736 as ctl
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
    import observe,burst,r70_live as live,vla_runtime as v,rclpy
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    from std_msgs.msg import String
    from rclpy.qos import qos_profile_sensor_data
    fit,targets,_=load_inputs(); burst.select=d.post_only
    remaining=set(d.load(MEM)['priority_candidates'])
    detector=d.perception(('ground','aerial')); model=v.Runtime()
    def drive(n,buf,state,folder,yaw):
        pub=n.create_publisher(Twist,'/'+os.environ['R54_SIM_KEY'],1)
        client=n.create_client(Empty,'/request_nomotion_update')
        topics={'model':'/rescue/r46/model','victims':'/rescue/vla/victims','mission':'/rescue/vla/mission_status','events':'/rescue/vla/events'}
        pubs={k:n.create_publisher(String,t,qos_profile_sensor_data) for k,t in topics.items()}
        statuses={k:('PENDING' if k in remaining else 'SECONDARY_REVIEW') for k in targets}
        visits=[]; pred=None; phase='SURVEY'; selected=None
        def emit(k,payload):
            msg=String();msg.data=json.dumps(dict(payload,session_id=out.name),allow_nan=False);pubs[k].publish(msg)
        def telemetry():
            emit('victims',{'targets':[dict(target_id=k,map_xy=p,eligible_for_visit=statuses[k]=='READY',mission={'visit_verified':False},r73_status=statuses[k]) for k,p in sorted(targets.items())]})
            emit('mission',dict(state=phase,selected_target=selected,reported=[],candidate_status=statuses,physical_motion_authorized=False))
        timer=n.create_timer(.5,telemetry)
        original=ctl.steer;subs=[]
        try:
            for index in range(len(remaining)):
                require(not STOP.exists(),'OPERATOR_STOP')
                phase='SURVEY';selected=None;telemetry()
                seed=d.refresh(n,buf,pub,client,state,yaw)
                print('R732_CAMERA_SYNC_START',flush=True)
                print('R735_SURVEY',index+1,'REMAINING',sorted(remaining),flush=True)
                try:
                    gn,an,g,a=d.capture(n)
                except RuntimeError as error:
                    if str(error)!='LIVE_SYNC_TIMEOUT' or index==0 or not state.get('stop_confirmed'):
                        raise
                    require(not STOP.exists(),'OPERATOR_STOP')
                    print('R735_RETRY_AFTER_STOP',index+1,flush=True)
                    seed=d.refresh(n,buf,pub,client,state,yaw)
                    require(not STOP.exists(),'OPERATOR_STOP')
                    gn,an,g,a=d.capture(n)
                print('R735_SYNC_OK',index+1,gn,an,flush=True)
                (out/'r732_camera_ready.flag').touch()
                print('R732_CAMERA_SYNC_OK',gn,an,flush=True)
                rows=live.candidates(detector.infer('aerial',an,**a,sensor_stamps_ns=dict.fromkeys(a,an)),'aerial',an)
                live.measure(rows,g,a);live.project68(rows,a,'aerial')
                matched={};ambiguous=set()
                for row in rows:
                    if 'warm_xyz' not in row:continue
                    xy=rotate(np.array([row['warm_xyz'][:2]]),fit['yaw'])[0]+fit['offset']
                    ids=[k for k,p in targets.items() if math.dist(xy,p)<=.4]
                    if len(ids)!=1 or ids[0] not in remaining:continue
                    k=ids[0]
                    if k in matched:ambiguous.add(k)
                    matched[k]=dict(row,track=k,memory_target_id=k)
                for k in ambiguous:matched.pop(k,None)
                plans={}
                for k in sorted(remaining):
                    statuses[k]='AMBIGUOUS' if k in ambiguous else 'NOT_VISIBLE'
                    if k not in matched:continue
                    try:plans[k]=plan_for(k,seed,targets);statuses[k]='READY'
                    except RuntimeError as exc:
                        if str(exc)!='NO_SAFE_PATH':raise
                        statuses[k]='NO_SAFE_PATH'
                telemetry()
                if not plans:break
                cmd='Enkazı keşfet ve kazazede adaylarını incele.'
                inp,slots=live.pack(v,g,a,gn,an,cmd,[matched[k] for k in sorted(plans)])
                y,ms=model.infer(inp);pred=v.decision(y,slots,cmd,'R73_LIVE',ms)
                visit=out/('decision_%02d.json'%index);d.save(visit,pred);emit('model',pred)
                if pred['raw_action']!='VERIFY' or not pred['selected_target']:break
                tid=pred['selected_target']['target_id'];require(tid in plans,'UNKNOWN_SELECTION')
                if len(slots)>1:
                    probe=live.probe(v,model,inp,slots,cmd);d.save(out/('order_%02d.json'%index),probe)
                    require(probe['stable'] and all(t['track']==tid for t in probe['trials']),'UNSTABLE_TARGET')
                selected=tid; data,segs,guard=plans[tid];ctl.allowed=lambda:guard
                pose=d.refresh(n,buf,pub,client,state,yaw)
                require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
                legdir=out/tid;legdir.mkdir();d.save(legdir/'drive.json',data)
                phase='NAVIGATING';statuses[tid]='NAVIGATING';telemetry()
                print('R73_LIVE_ONNX',tid,'VERIFY',flush=True)
                def guided(p,segments,goal,cursor):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    return original(p,segments,goal,cursor)
                ctl.steer=guided
                state.update(target=tid,status='HOLD',stop_confirmed=False)
                ctl.leg(n,buf,state,legdir,yaw,tid,segs,data['goal'],pub,client,subs)
                require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
                require(sum(r['after_stop'] and r['stamp_ns']>state['stop_ns'] for r in state['frames'])>=3,'POST_STOP_FRAMES_MISSING')
                evidence=d.inspect_stop(legdir,state,detector)
                for sub in subs:n.destroy_subscription(sub)
                subs.clear();remaining.remove(tid);statuses[tid]='VISITED_'+evidence
                visits.append(dict(target_id=tid,ground_evidence=evidence,stop_confirmed=True,frames=len(state['frames'])))
                phase='STOPPED';emit('events',dict(event='ARRIVED',target_id=tid));telemetry()
                d.save(out/'result.json',dict(status='IN_PROGRESS',visits=visits,candidate_status=statuses,physical_motion_authorized=False))
            phase='STOPPED';telemetry()
            d.save(out/'result.json',dict(status='SURVEY_LIMIT' if remaining else 'PRIORITY_VISITS_COMPLETE',visits=visits,candidate_status=statuses,physical_motion_authorized=False))
            print('R73_RESULT',statuses,flush=True)
            # Keep stopped simulation and panel available until operator STOP or timeout.
            until=time.monotonic()+120
            while time.monotonic()<until and not STOP.exists():
                pub.publish(Twist());rclpy.spin_once(n,timeout_sec=.1)
        finally:
            pub.publish(Twist());ctl.steer=original;n.destroy_timer(timer)
            for sub in subs:n.destroy_subscription(sub)
    def localized_drive(*args, **kwargs):
        (out/'r73_localized.flag').touch()
        return drive(*args, **kwargs)
    ctl.drive=localized_drive;observe.main(out)

def launch(check_only):
    import run,observe,burst,rclpy,cv_bridge,tf2_ros,yaml
    from ament_index_python.packages import get_package_prefix
    for pkg in ('ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager'):get_package_prefix(pkg)
    fit,targets,eligible=load_inputs()
    seed=list(map(float,(B/'origin.txt').read_text().split()))
    data,segs,guard=plan_for(sorted(eligible)[0],seed,targets)
    require(not STOP.exists(),'R70_STOP exists')
    out=B/'r73_drives'/secrets.token_hex(6)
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
        print('R73_DRIVE_CHECK_OK')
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
            for item in ('server','bridge','air_rgb','air_thermal','air_depth','map','amcl','lifecycle'):
                if item in jobs:require(jobs[item].poll() is None,item+' exited')
            time.sleep(.1)
        require(jobs[name].returncode==0,name+' failed '+(out/(name+'.log')).read_text(errors='replace')[-600:])
    def kill(name,sig):
        try:os.killpg(jobs[name].pid,sig)
        except ProcessLookupError:pass
    try:
        start('server','gz','sim','-s','-r',world)
        start('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(out/'bridge.yaml'))
        for channel in ('rgb','thermal','depth'):
            start('air_'+channel,'ros2','run','ros_gz_bridge','parameter_bridge',
                  '/aerial/'+channel+'@sensor_msgs/msg/Image[gz.msgs.Image',
                  '--ros-args','-r','__node:=r735_air_'+channel)
        start('sensors',sys.executable,'ready.py','sensors')
        wait('sensors',70)
        start('gui','gz','sim','-g')
        start('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
        start('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
        start('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r70_manager','-p','autostart:=true','-p','use_sim_time:=true','-p',"node_names:=['map_server','amcl']")
        start('map_ready',sys.executable,'ready.py','map')
        wait('map_ready',70)
        os.environ.update(RESCUE_PANEL_RESULTS=str(out),RESCUE_VLA_RESULT=str(out/'result.json'),RESCUE_VICTIM_RESULT=str(out/'result.json'))
        start('drive',sys.executable,'-u','-c',
              "from r736_drive import child,Path,sys; child(Path(sys.argv[1]))",out,visible=True)
        loc_deadline=time.monotonic()+200
        while not (out/'r732_camera_ready.flag').exists():
            require(not STOP.exists(),'OPERATOR_STOP')
            require(jobs['drive'].poll() is None,'DRIVE_EXIT_BEFORE_CAMERA_SYNC')
            require(time.monotonic()<loc_deadline,'STARTUP_CAMERA_TIMEOUT')
            time.sleep(.1)
        start('panel','bash',B/'SEVDE_CANLI_WEB_PANEL_V2/baslat.sh','--port','8773')
        print('SEVDE_PANEL http://127.0.0.1:8773/',flush=True)
        wait('drive',6000)
        result=d.load(out/'result.json')
        require('visits' in result,'INCOMPLETE_CAPTURE')
        print('R73_SIM_DONE',result,flush=True)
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
