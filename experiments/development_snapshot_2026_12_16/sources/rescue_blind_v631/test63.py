from search63 import *
import unittest
class Test(unittest.TestCase):
    def test_yaw(self):
        r=dict(status='BLOCKED',reason='RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE',nav_tangent_rad=.9)
        self.assertEqual(corrected(r,[1,2,0],None),[1,2,.9])
        self.assertIsNone(corrected(r,[1,2,0],'lock'))
        self.assertIsNone(corrected(dict(r,reason='RuntimeError: NAV2_PREFLIGHT_REJECTED'),[1,2,0],None))
    def test_clear(self):
        g=np.zeros((80,80),np.uint8);g[20,20]=254;g[30,60]=255
        cm=Cost(g,.05,[0,0])
        self.assertLess(cm.clearance([1.7,1]),1.3)
        self.assertGreater(cm.clearance([3.,1]),1.3)
        self.assertEqual(cm.clearance([3.,1.5]),0)
        self.assertEqual(cm.clearance([-1.,1.5]),0)
    def test_filter(self):
        m=dict(frame_id='map',map_chassis_xyz=[0,0,0],map_chassis_quat=[0,0,0,1])
        g=np.zeros((200,200),np.int8);g[:,174:]=-1
        a=dict(grid=g,resolution=.05,origin_xyz=[-5,-5,0],origin_quaternion=[0,0,0,1])
        cm=Cost(np.zeros_like(g,dtype=np.uint8),.05,[-5,-5])
        _,goals=proposals(a,m,[],cm,{})
        self.assertTrue(goals)
        self.assertTrue(all(math.hypot(*p[:2])<=1.5 for p in goals))
        cm=Cost(np.full_like(g,254,dtype=np.uint8),.05,[-5,-5])
        self.assertFalse(proposals(a,m,[],cm,{})[1])
