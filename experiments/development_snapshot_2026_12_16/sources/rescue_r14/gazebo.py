"""Gazebo Harmonic only, in a dedicated random transport partition."""
import os,time,math,subprocess,uuid,signal
class Lab:
    def __init__(self,path,out):
        os.environ['GZ_PARTITION']='r14_'+uuid.uuid4().hex
        from gz.transport13 import Node
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.msgs10.twist_pb2 import Twist
        self.Twist=Twist
        self.pose=None
        self.node=Node()
        self.pub=self.node.advertise('/r14/lab_vel',Twist)
        if not self.node.subscribe(Odometry,'/r14/lab_odom',self.update):raise RuntimeError('NO_SUBSCRIPTION')
        self.log=open(out/'gazebo.log','w')
        self.proc=subprocess.Popen(['gz','sim','-r',str(path.resolve())],stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
    def update(self,msg):
        q=msg.pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.z*q.z+q.y*q.y))
        self.pose=(msg.pose.position.x,msg.pose.position.y,yaw,time.monotonic())
    def send(self,v,w):
        t=self.Twist()
        t.linear.x=v
        t.angular.z=w
        self.pub.publish(t)
    def ready(self):
        deadline=time.monotonic()+65
        while self.pose is None and self.proc.poll() is None and time.monotonic()<deadline:time.sleep(.1)
        if self.pose is None or math.hypot(*self.pose[:2])>.1:raise RuntimeError('GAZEBO_ODOM_NOT_READY')
    def drive(self,p):
        deadline=time.monotonic()+100
        x0,y0=self.pose[:2]
        try:
            while time.monotonic()<deadline:
                x,y,yaw,stamp=self.pose
                if self.proc.poll() is not None or time.monotonic()-stamp>.45:raise RuntimeError('STALE_ODOM')
                delta=math.dist([x,y],p)
                if delta<.07:
                    self.send(0.,0.)
                    time.sleep(.18)
                    if math.dist(self.pose[:2],p)>.14:raise RuntimeError('STOP_DRIFT')
                    return list(self.pose[:2])
                if abs((p[0]-x0)*(y-y0)-(p[1]-y0)*(x-x0))/max(.01,math.dist(p,[x0,y0]))>.22:raise RuntimeError('OFF_PATH')
                err=math.remainder(math.atan2(p[1]-y,p[0]-x)-yaw,2*math.pi)
                self.send(min(.85,delta*1.5) if abs(err)<.12 else 0.,max(-1.6,min(1.6,3*err)))
                time.sleep(.025)
            raise RuntimeError('STEP_TIMEOUT')
        finally:self.send(0.,0.)
    def close(self):
        try:self.send(0.,0.)
        finally:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid,signal.SIGINT)
                    self.proc.wait(timeout=10)
                except ProcessLookupError:pass
                except subprocess.TimeoutExpired:os.killpg(self.proc.pid,signal.SIGTERM)
            self.log.close()
