from search63 import *
import unittest
class Transit(unittest.TestCase):
    def setUp(self):
        self.m=dict(frame_id='map',map_chassis_xyz=[0,0,0],map_chassis_quat=[0,0,0,1])
        g=np.zeros((180,180),np.int8);g[:,158:]=-1
        self.a=dict(grid=g,resolution=.1,origin_xyz=[-9,-9,0],origin_quaternion=[0,0,0,1])
        self.cm=Cost(np.zeros_like(g,dtype=np.uint8),.1,[-9,-9])
    def test_transition(self):
        self.assertFalse(proposals(self.a,self.m,[],self.cm,{})[1])
        goals=transit(self.a,self.m,[],[],self.cm,{})
        self.assertTrue(goals)
        self.assertTrue(all(.6<=math.hypot(x,y)<=1.49 and x>0 for x,y,_ in goals))
    def test_block(self):
        self.cm.g[:]=254
        self.assertFalse(transit(self.a,self.m,[],[],self.cm,{}))
    def test_no_frontier(self):
        self.a['grid'][:]=0
        self.assertFalse(transit(self.a,self.m,[],[],self.cm,{}))
