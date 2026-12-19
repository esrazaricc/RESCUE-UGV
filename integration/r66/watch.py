"""Sevde V1 / R65, passive WSL observer. No control topic access."""
import os,sys,math,time,json,signal,io,zipfile,subprocess,threading,base64
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np
from PIL import Image
B=Path(__file__).resolve().parent
R=B.parent/'R65'
topics={'ground_rgb':'/rescue_ugv/camera','ground_depth':'/rescue_ugv/depth','ground_thermal':'/rescue_ugv/thermal',**{'aerial_'+k:'/aerial/'+k for k in ('rgb','thermal','depth')}}
def jpeg(a,k):
    if not k.endswith('rgb'):
        a=a.astype(float);ok=np.isfinite(a)
        if not ok.any():raise ValueError('No valid values')
        lo,hi=np.min(a[ok]),np.max(a[ok])
        a=np.where(ok,(a-lo)*255/max(hi-lo,1e-8),0).clip(0,255).astype('uint8')
        if k.endswith('depth'):a=np.where(ok,255-a,0).astype('uint8')
    f=io.BytesIO();Image.fromarray(a).save(f,'JPEG',quality=82);return f.getvalue()
def uri(b):return 'data:image/jpeg;base64,'+base64.b64encode(b).decode()
def triple(data,prefix):
    with np.load(io.BytesIO(data),allow_pickle=False) as a:
        return {prefix+'_'+k:uri(jpeg(a[k],k)) for k in ('rgb','thermal','depth')}
def archive(path):
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('result.json'));names=set(z.namelist())
        data=dict(archive=Path(path).name,status=meta['status'],images={},trace=[],completed=[],stops={})
        if 'views.zip' in names:
            with zipfile.ZipFile(io.BytesIO(z.read('views.zip'))) as a:data['images'].update(triple(a.read('view_0.npz'),'aerial'))
        for k in ['V001','V003','V004','V002']:
            prefix=k+'/'
            if prefix+'localization.json' not in names:
                if k!='V001' or 'localization.json' not in names or 'mission.json' in names:continue
                prefix=''
            d=json.loads(z.read(prefix+'localization.json'))
            data['trace']+= [x[1] for x in d.get('trace',[])[::6]]
            if not d.get('frames') or not d.get('stop_confirmed'):continue
            data['completed'].append(k);data['active']=k
            data['stops'][k]=dict(images=triple(z.read(prefix+d['frames'][-1]['file']),'ground'),pose=d['estimated_pose'],distance=d['remaining_m'],count=len(d['frames']))
        return data
def export(src,out):
    data=archive(src)
    page=(B/'panel.html').read_text().replace('/*RECORD*/null',json.dumps(data).replace('<','\\u003c'))
    Path(out).write_text(page)
def serve():
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from sensor_msgs.msg import Image as Msg,LaserScan
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer,TransformListener,TransformException
    from rclpy.qos import qos_profile_sensor_data as qos
    from cv_bridge import CvBridge
    proc=Path('/proc')/str(os.getppid())
    d=Path(sys.argv[1])
    if os.environ.get('GZ_PARTITION')!='r54_'+proc.name or not (d/'scene.sdf').exists():
        raise RuntimeError('Launch via run.py')
    rclpy.init(args=[])
    n=rclpy.create_node('sevde_r64_observer',parameter_overrides=[Parameter('use_sim_time',value=True)])
    buf=Buffer();listener=TransformListener(buf,n);cv=CvBridge()
    images={};values={};history=[];snapshot=[b'{}'];last=[None,0]
    def receive(m,k):
        now=time.monotonic()
        if now-images.get(k,(-10,))[0]<.45:return
        try:images[k]=(now,jpeg(cv.imgmsg_to_cv2(m,'rgb8' if k.endswith('rgb') else 'passthrough'),k))
        except Exception as exc:print(k,exc,flush=True)
    for k,topic in topics.items():n.create_subscription(Msg,topic,lambda m,k=k:receive(m,k),qos)
    def odom(m):
        t=m.twist.twist;values['speed']=(time.monotonic(),math.hypot(t.linear.x,t.linear.y));values['turn']=(time.monotonic(),t.angular.z)
    def scan(m):
        values['lidar']=(time.monotonic(),min((v for v in m.ranges if math.isfinite(v) and m.range_min<=v<=m.range_max),default=None))
    n.create_subscription(Odometry,'/model/rescue_ugv/odometry',odom,qos)
    n.create_subscription(LaserScan,'/rescue_ugv/scan',scan,qos)
    def update():
        now=time.monotonic();t=n.get_clock().now().nanoseconds
        if t!=last[0]:last[:]=[t,now]
        active=now-last[1]<2 and t>0 and proc.exists()
        s=dict(time=time.time(),clock=t/1e9,running=active,trace=history,images={},status='HAZIRLIK',completed=[])
        try:
            mission=json.loads((d/'mission.json').read_text())
            for k in ('completed','active','status','reason'):s[k]=mission.get(k)
        except (OSError,ValueError):pass
        for k,(stamp,v) in values.items():
            if active and now-stamp<1.5 and v is not None and math.isfinite(v):s[k]=v
        try:
            tf=buf.lookup_transform('map','rescue_ugv/chassis',Time())
            lag=t-tf.header.stamp.sec*10**9-tf.header.stamp.nanosec
            if active and -.5e9<=lag<=1e9:
                a=tf.transform.translation;q=tf.transform.rotation
                s['pose']=[a.x,a.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))]
                if not history or math.dist(history[-1],s['pose'][:2])>.04:history.append(s['pose'][:2])
        except TransformException:pass
        s['images']={k:True for k,(stamp,v) in images.items() if active and now-stamp<(4 if k.startswith('aerial') else 1.6)}
        snapshot[0]=json.dumps(s,allow_nan=False).encode()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            path=self.path.split('?')[0];mime='application/json'
            if path=='/':data=(B/'panel.html').read_bytes();mime='text/html; charset=utf-8'
            elif path=='/api/live':data=snapshot[0]
            elif path=='/api/vla':
                try:
                    data=(B/'vla_live.json').read_bytes()
                except OSError:
                    data=b'{}'

            elif path.startswith('/api/camera/') and path[12:] in images:
                data=images[path[12:]][1];mime='image/jpeg'
            else:return self.send_error(404)
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers()
            try:self.wfile.write(data)
            except OSError:pass
    server=ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print('http://127.0.0.1:8765/   ROS',os.environ['ROS_DOMAIN_ID'],flush=True)
    (d/'panel_ready').touch()
    next_update=0
    try:
        while proc.exists() and rclpy.ok():
            rclpy.spin_once(n,timeout_sec=.12)
            if time.monotonic()>=next_update:
                next_update=time.monotonic()+.35
                update()
    finally:
        server.shutdown();server.server_close();n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':
    if sys.argv[1:2]==['--archive']:export(sys.argv[2],sys.argv[3])
    else:
        try:serve()
        except KeyboardInterrupt:pass
