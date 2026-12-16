import unittest, tempfile, math
from types import SimpleNamespace as S
from unittest.mock import patch
from pathlib import Path
import numpy as np
import go, scene
from xml.etree import ElementTree as ET

def image(z,enc='32FC1',big=False):
    typ=('>' if big else '<')+('f4' if enc=='32FC1' else 'u2')
    a=np.full((240,322),z,dtype=typ)
    return S(width=320,height=240,encoding=enc,is_bigendian=big,step=a.strides[0],data=a.tobytes())

class Geometry(unittest.TestCase):
    def setUp(self):
        self.g=np.zeros((240,240),np.int8)
        self.m=(self.g,(-6,-6),.05)
    def test_angles(self):
        candidates=list(go.goals((0,0),(4,0)))
        self.assertEqual(len(candidates),3)
        self.assertAlmostEqual(candidates[0][0],2)
        for x,y,a in candidates:
            self.assertAlmostEqual(x+2*math.cos(a),4)
            self.assertAlmostEqual(y+2*math.sin(a),0)
    def test_outside(self):
        self.assertEqual(go.area(*self.m,(-6.001,0)),'OUTSIDE')
    def test_unknown(self):
        self.g[120,160]=-1
        self.assertEqual(go.area(*self.m,(2,0)),'UNKNOWN')
    def test_stop(self):
        self.g[120,185]=100
        self.assertEqual(go.area(*self.m,(2,0)),'STOP_CLEARANCE')
        self.assertEqual(go.area(*self.m,(2,0),False),'FREE')
    def test_unknown_crossing(self):
        self.g[:,125]=-1
        self.assertNotEqual(go.path_ok(self.m,[(0,0),(2,0)],(2,0,0)),'FREE')
    def test_path(self):
        self.assertEqual(go.path_ok(self.m,[(0,0),(2,0)],(2,0,0)),'FREE')
    def test_end(self):
        self.assertEqual(go.path_ok(self.m,[(0,0),(1,0)],(2,0,0)),'ENDPOINT')
    def test_depth(self):
        self.assertAlmostEqual(go.depth_range(image(1.64)),1.64)
        self.assertAlmostEqual(go.depth_range(image(1640,'16UC1',True)),1.64)
        self.assertIsNone(go.depth_range(image(float('nan'))))
    def test_room(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t); src=p/'a.sdf'
            src.write_text("""<sdf><world><model name="ground"/><model name="junk"/>
            <model name="rescue_ugv"><pose>1 1 .2 0 0 1</pose><sensor name="victim_depth_camera">
            <topic>/rescue_ugv/depth</topic><pose>.36 0 .12 0 0 0</pose></sensor></model>
            <model name="victim_01"><pose/></model></world></sdf>""")
            scene.build(src,p)
            self.assertEqual(len(ET.parse(p/'room.sdf').findall('world/model')),7)
            self.assertEqual(len((p/'room.pgm').read_bytes().split(b'\n',3)[3]),244**2)

# Exercise the real mission loop with deterministic, in-memory ROS interfaces.
# No DDS, Gazebo, ROS time or dynamics in this test.
class Flow(unittest.TestCase):
    def simulate(self,codes=(0,),execute=True,z=1.64,navcode=0):
        callbacks={}; seq=iter(codes); xy=[0.,0.,0.]; hits=[]; tick=[0]
        q=S(x=0.,y=0.,z=0.,w=1.)
        grid=S(header=S(frame_id='map'),info=S(origin=S(orientation=S(x=0.,y=0.,z=0.,w=1.),position=S(x=-6,y=-6)),height=240,width=240,resolution=.05),data=np.zeros((240,240),np.int8))
        stamp=S(sec=0,nanosec=0)
        zero=S(x=0,y=0,z=0)
        def spin(*a,**kw):
            tick[0]+=1
            stamp.nanosec=tick[0]*10000000
            for name,cb in callbacks.items():
                if name=='/clock': cb(S(clock=stamp))
                if name=='/map': cb(grid)
                if name.endswith('/scan'): cb(S())
                if name.endswith('/odometry'): cb(S(header=S(stamp=stamp),twist=S(twist=S(linear=zero,angular=zero))))
                if name.endswith('/depth'):
                    m=image(z);m.header=S(stamp=stamp);cb(m)
        class Node:
            def __init__(self,*a,**k): pass
            def create_subscription(self,cls,name,cb,qos): callbacks[name]=cb
            def destroy_node(self): pass
            def get_publishers_info_by_topic(self,name):
                return [S(node_name={'/clock':'rescue_bridge_clock','/cmd_vel':'collision_monitor','/rescue_ugv/cmd_vel_request':'rescue_nav2_watchdog_bridge','/model/rescue_ugv/cmd_vel':'rescue_safety_watchdog_v2'}[name])]
        class Buffer:
            def lookup_transform(self,*a):
                return S(header=S(stamp=stamp),transform=S(translation=S(x=xy[0],y=xy[1]),rotation=q))
        def future(x):return S(done=lambda:True,result=lambda:x)
        class Client:
            def __init__(self,n,c,name): self.plan=name.startswith('/compute')
            def server_is_ready(self): return True
            def send_goal_async(self,m):
                p=m.goal if self.plan else m.pose
                code=next(seq) if self.plan else navcode
                if not self.plan:
                    hits.append(p)
                    if not code:
                        xy[:2]=go.xy(p.pose.position)
                        q.z=p.pose.orientation.z;q.w=p.pose.orientation.w
                path=S(header=S(frame_id='map'),poses=[p])
                resp=S(status=6 if code else 4,result=S(error_code=code,path=path))
                return future(S(accepted=True,get_result_async=lambda:future(resp)))
        def pose(): return S(header=S(),pose=S(position=S(),orientation=S()))
        modules={'rclpy':S(init=lambda **k:None,shutdown=lambda:None,spin_once=spin),
            'rclpy.node':S(Node=Node),'rclpy.action':S(ActionClient=Client),
            'rclpy.signals':S(SignalHandlerOptions=S(NO=0)),'rclpy.parameter':S(Parameter=lambda *a,**k:None),
            'rclpy.time':S(Time=S),'rclpy.qos':S(QoSProfile=S,DurabilityPolicy=S(TRANSIENT_LOCAL=1),qos_profile_sensor_data=1),
            'nav2_msgs.action':S(ComputePathToPose=S(Goal=S),NavigateToPose=S(Goal=S)),
            'nav_msgs.msg':S(OccupancyGrid=S,Odometry=S),'sensor_msgs.msg':S(Image=S,LaserScan=S),
            'geometry_msgs.msg':S(PoseStamped=pose),'action_msgs.msg':S(GoalStatusArray=S),
            'tf2_ros':S(Buffer=Buffer,TransformListener=lambda *a:None,TransformException=ValueError),
            'rosgraph_msgs.msg':S(Clock=S)}
        with patch.dict('sys.modules',modules):
            result=go.run(S(x=4.,y=0.,room=True,execute_sim=execute),lambda *a,**k:None,dict(sent=0))
        return result,len(hits)
    def test_plan_only(self):self.assertEqual(self.simulate(execute=False),('PLAN_OK',0))
    def test_first(self):self.assertEqual(self.simulate(),('POSE_DEPTH_CONSISTENT',1))
    def test_fallback(self):self.assertEqual(self.simulate((208,206,0)),('POSE_DEPTH_CONSISTENT',1))
    def test_exhausted(self):self.assertEqual(self.simulate((208,208,208)),('NO_VALID_GOAL',0))
    def test_tf_stop(self):self.assertEqual(self.simulate(navcode=102),('NAV_FAILED_102',1))
    def test_bad_depth(self):self.assertEqual(self.simulate(z=4.),('DEPTH_MISMATCH',1))
    def test_start_blocked(self):
        with self.assertRaisesRegex(RuntimeError,'PLAN_FAILED_205'): self.simulate((205,))
if __name__=='__main__':unittest.main()
