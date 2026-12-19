import sys,types,tempfile,os,json,math
from types import SimpleNamespace as O
from pathlib import Path
import numpy as np
import controller
def mod(key,**kw):
    sys.modules[key]=O(**kw)
def twist():return O(linear=O(x=0),angular=O(z=0))
mod('geometry_msgs.msg',Twist=twist)
mod('std_srvs.srv',Empty=O(Request=object))
mod('sensor_msgs.msg',Image=object)
mod('rclpy.qos',qos_profile_sensor_data=1)
mod('rclpy.time',Time=lambda **kw:0)
mod('tf2_ros',TransformException=RuntimeError)
mod('cv_bridge',CvBridge=lambda:O(imgmsg_to_cv2=lambda m,k:np.zeros((240,320,3) if k=='rgb8' else (240,320),m.dtype)))
os.environ.update(GZ_PARTITION='r54_mock',R54_SIM_KEY='sim_r54_'+'0'*20)
class Node:
    def __init__(self,fail):
        self.cmd=twist();self.p=[-12.77,-1.19,0];self.t=5000000000;self.sub={};self.fail=fail
        self.state=dict(variance=[.002]*3,ranges=[5.]*1440,amcl=self.p)
    def create_publisher(self,*a):return O(publish=lambda m:setattr(self,'cmd',m),get_subscription_count=lambda:1)
    def create_client(self,*a):return O(service_is_ready=lambda:False)
    def create_subscription(self,typ,topic,cb,q):self.sub[topic]=cb;return topic
    def destroy_subscription(self,topic):del self.sub[topic]
    def count_publishers(self,k):return 1
    def get_clock(self):return O(now=lambda:O(nanoseconds=self.t))
    def stamp(self):return O(sec=self.t//10**9,nanosec=self.t%10**9)
    def lookup_transform(self,*args):return O(header=O(stamp=self.stamp()),transform=O(translation=O(x=self.p[0],y=self.p[1]),rotation=self.p[2]))
    def step(self,**kw):
        self.t+=50000000
        v=self.cmd.linear.x;w=self.cmd.angular.z
        self.p[0]+=.05*v*math.cos(self.p[2]);self.p[1]+=.05*v*math.sin(self.p[2]);self.p[2]+=.05*w
        self.state.update(odom_ns=self.t,scan_ns=self.t,amcl_ns=self.t,speed=v,turn=abs(w))
        if self.state.get('target')==self.fail:self.state['ranges'][1]=.4
        if self.t%200000000==0:
            for topic,cb in self.sub.items():cb(O(header=O(stamp=self.stamp()),dtype={'camera':'uint8','thermal':'uint16','depth':'float32'}[topic.split('/')[-1]]))
mod('rclpy',ok=lambda:True,spin_once=lambda n,**k:n.step(**k))
for fail in ('','V003'):
    n=Node(fail)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        try:controller.drive(n,n,n.state,d,lambda h:h)
        except RuntimeError as e:assert fail and str(e)=='LIDAR_HOLD',e
        r=json.loads((d/'mission.json').read_text())
        assert len(r['completed'])==(1 if fail else 4)
        assert not n.sub and n.cmd.linear.x==n.cmd.angular.z==0
        for k in r['completed']:
            a=json.loads((d/k/'localization.json').read_text())
            assert a['stop_confirmed'] and len(a['frames'])>=3 and all((d/k/i['file']).exists() for i in a['frames'])
        print('VERIFIED',r)
