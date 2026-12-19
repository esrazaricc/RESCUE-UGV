"""R65 four-stop simulation only. Standalone ROS domain and Gazebo partition."""
from pathlib import Path
import os,sys,hashlib,signal,subprocess,tempfile,zipfile,json,xml.etree.ElementTree as ET
B=Path(__file__).resolve().parent
def prepare(src,d):
    if hashlib.sha256(src.read_bytes()).hexdigest()!='a85e6131c6aa6054c1d89741fbf6b9bc5bd14fac15de6cda713c0cdeb7ebc85e':raise ValueError('Beklenen Sevde SDF bulunamadı')
    tree=ET.parse(src)
    import aerial; aerial.add(tree)
    for uri in tree.iter('uri'):
        p=(src.parent/uri.text.strip()).resolve()
        if not p.is_file():raise FileNotFoundError(p)
        uri.text=p.as_uri()
    import secrets
    key='sim_r54_'+secrets.token_hex(10)
    os.environ['R54_SIM_KEY']=key
    plugin=tree.find(".//model[@name='rescue_ugv']/plugin[@filename='gz-sim-diff-drive-system']/topic")
    if plugin.text!='/model/rescue_ugv/cmd_vel':raise RuntimeError('Drive plugin mismatch')
    plugin.text='/'+key
    (d/'bridge.yaml').write_text((B/'bridge.yaml').read_text().replace('TOKEN',key))
    world=d/'scene.sdf';tree.write(world,encoding='utf-8',xml_declaration=True)
    return world
def mission_summary(d):
    m=json.loads((d/'mission.json').read_text())
    order=['V001','V003','V004','V002']
    if m.get('status')!='SIM_FOUR_STOPS_CAPTURED' or m.get('completed')!=order or m.get('active') is not None:
        raise RuntimeError('MISSION_INCOMPLETE')
    counts={}
    for k in order:
        folder=d/k
        a=json.loads((folder/'localization.json').read_text())
        frames=a.get('frames',[])
        if a.get('target')!=k or a.get('status')!='SIM_POSE_REACHED_BURST' or a.get('stop_confirmed') is not True or len(frames)<3:
            raise RuntimeError('INCOMPLETE_STOP '+k)
        if any(not (folder/r['file']).is_file() for r in frames):
            raise RuntimeError('MISSING_FRAME '+k)
        counts[k]=len(frames)
    return dict(status=m['status'],completed=order,frame_counts=counts)

def run():
    os.chdir(B)
    if sys.argv[1:] not in (['--check'],['--gazebo-four']):raise SystemExit('Use --check or --gazebo-four')
    os.environ.update(GZ_PARTITION='r54_'+str(os.getpid()),ROS_DOMAIN_ID=str(40+os.getpid()%55),ROS_LOCALHOST_ONLY='1')
    os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    dest=Path('/mnt/c/Users/Esra/Downloads')
    if not dest.is_dir():dest=B
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);jobs=[];report={'physical_motion_authorized':False,'simulation_only':True,'registration_validated':False}
        def launch(name,*args,limit=None):
            print(name,flush=True)
            with (d/(name+'.log')).open('w') as f:
                p=subprocess.Popen(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append(p)
                if limit is not None:
                    if name=='localization':
                        import time
                        end=time.monotonic()+limit
                        with (d/'localization.log').open(errors='replace') as log:
                            while p.poll() is None:
                                chunk=log.read()
                                if chunk:print(chunk,end='',flush=True)
                                if time.monotonic()>end:raise RuntimeError('MISSION_TIMEOUT')
                                time.sleep(.5)
                    rc=p.wait(timeout=limit)
                    print((d/(name+'.log')).read_text(errors='replace')[-650:],flush=True)
                    if rc==42 and name.startswith('aerial_'):return 42
                    if rc:raise RuntimeError(name+' failed')
                    return 0
                return p
        try:
            world=prepare(Path.home()/'SEVDE_R49_ENKAZ_FINAL/R49_SEVDE_ENKAZ_FINAL.sdf',d)
            from ament_index_python.packages import get_package_prefix
            import rclpy,tf2_ros,cv_bridge,controller
            import selftest,audit; selftest.test();audit.test()
            controller.route()
            for pkg in ['ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager','tf2_ros','std_srvs']:get_package_prefix(pkg)
            launch('sdf','gz','sdf','-k',world,limit=30)
            if '--check' in sys.argv:report['status']='CHECK_OK';return
            launch('gz','gz','sim','-s','-r',world)
            launch('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(d/'bridge.yaml'))
            launch('sensors',sys.executable,'ready.py','sensors',limit=68)
            for attempt in ('first','retry'):
                air=launch('air_bridge_'+attempt,'ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-r','__node:=r62b_air_bridge','-p','config_file:='+str(B/'air.yaml'))
                rc=launch('aerial_'+attempt,sys.executable,'-u','aerial.py',d,attempt,limit=100)
                if rc:
                    try:
                        result=subprocess.run(['gz','topic','-l'],capture_output=True,text=True,timeout=6)
                        (d/('topics_'+attempt+'.log')).write_text(result.stdout+result.stderr)
                    except Exception as e:print('TOPIC_LIST',e)
                for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
                    try:os.killpg(air.pid,sig)
                    except ProcessLookupError:break
                    try:air.wait(timeout=3);break
                    except subprocess.TimeoutExpired:pass
                if air.poll() is None:raise RuntimeError('AIR_BRIDGE_STOP')
                if not rc:break
                if attempt=='retry':raise RuntimeError('AERIAL_TIMEOUT see air_retry.json')
                print('AIR_BRIDGE_RETRY',flush=True)
            if os.environ.get('R65_HEADLESS')!='1':
                import time
                gui=launch('gui','gz','sim','-g')
                panel=launch('panel',sys.executable,'-u','watch.py',d)
                until=time.monotonic()+12
                while time.monotonic()<until and not (d/'panel_ready').exists() and panel.poll() is None:
                    time.sleep(.15)
                if (d/'panel_ready').exists():
                    print('SEVDE PANEL http://127.0.0.1:8765/',flush=True)

                else:
                    print('PANEL_UNAVAILABLE', (d/'panel.log').read_text(errors='replace')[-400:],flush=True)
                if gui.poll() is not None:print('GUI_EXIT', (d/'gui.log').read_text(errors='replace')[-400:],flush=True)
            launch('air_view','ros2','run','ros_gz_bridge','parameter_bridge',
                   *['/aerial/'+k+'@sensor_msgs/msg/Image[gz.msgs.Image' for k in ('rgb','thermal','depth')],
                   '--ros-args','-r','__node:=sevde_air_view')
            launch('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
            launch('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
            launch('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r53_manager','-p','use_sim_time:=true','-p','autostart:=true','-p',"node_names:=['map_server','amcl']")
            launch('map_ready',sys.executable,'ready.py','map',limit=68)
            with (d/'reference.txt').open('w') as f:
                jobs.append(subprocess.Popen(['gz','topic','-e','-t','/world/rescue_disaster_30x30_v4/dynamic_pose/info'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True))

            launch(
                'vla_sensor_bridge',
                B/'.venv/bin/python',
                '-u',
                B/'arzu_v10/vla_bridge/vla_sensor_bridge.py',
                '--ros-args',
                '-p','use_sim_time:=true',
                '-p','max_skew_s:=0.05',
                '-p','max_rate_hz:=5.0'
            )

            (B/'vla_live.json').unlink(missing_ok=True)

            launch(
                'vla_shadow',
                B/'.venv/bin/python',
                '-u',
                B/'vla_shadow.py'
            )
            launch('localization',sys.executable,'-u','observe.py',d,limit=2600)
            report.update(mission_summary(d))
        except BaseException as e:
            report['status']='HOLD';report['error']=repr(e);raise
        finally:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
                for p in jobs:
                    try:os.killpg(p.pid,sig)
                    except ProcessLookupError:pass
                for p in jobs:
                    try:p.wait(timeout=2)
                    except subprocess.TimeoutExpired:pass
                if all(p.poll()!=None for p in jobs):break
            if (d/'reference.txt').exists():
                try:audit.finish(d)
                except Exception as exc:report['audit_error']=repr(exc)
            print(report)
            if report.get('status')!='CHECK_OK':
                with tempfile.NamedTemporaryFile(dir=dest,prefix='R66_MISSION_',suffix='.zip',delete=False) as f:
                    with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
                        z.writestr('result.json',json.dumps(report,indent=2))
                        for p in d.rglob('*'):
                            if p.suffix in ('.log','.json','.npz','.zip'):z.write(p,p.relative_to(d))
                    print('Kayıt:',f.name)
if __name__=='__main__':run()
