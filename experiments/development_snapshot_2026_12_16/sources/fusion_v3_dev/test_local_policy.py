import unittest,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rescue_local_policy as lp
import rescue_frame_policy as fp

def tf(x=0,yaw=0):return dict(translation=[x,0,0],quat=Rotation.from_euler('z',yaw,degrees=True).as_quat().tolist())
class Test(unittest.TestCase):
 def test_no_change(self):self.assertEqual(lp.reason([[0,0],[1,1]],tf(),tf(),[5,5,0],[5,5,0])[0],None)
 def test_far_lever(self):
  a,b=tf(),tf(yaw=4);self.assertGreater(lp.local_shift([[10,0]],a,b),.4);self.assertIsNone(lp.reason([[0,0],[1,0]],a,b,[10,0,0],[10,0,0])[0])
 def test_local_shift(self):self.assertEqual(lp.reason([[0,0],[1,0]],tf(),tf(.16),[10,0,0],[10,0,0])[0],'LOCAL_ROUTE_FRAME_SHIFT')
 def test_target_odom(self):self.assertEqual(lp.reason([[0,0]],tf(),tf(),[10,0,0],[10.41,0,0])[0],'TARGET_ODOM_SHIFT')
 def test_real_consecutive_tf(self):
  rows=json.loads(Path(__file__).with_name('RECORDED_TF.json').read_text());self.assertEqual(len(rows),6)
  for a,b in zip(rows,rows[1:]):
   self.assertGreater(lp.local_shift([a['map_xy_m']],a['map_from_odom'],b['map_from_odom']),.4)
   self.assertLess(lp.local_shift([a['goal'],b['goal']],a['map_from_odom'],b['map_from_odom']),.15)
 def test_remaining(self):self.assertTrue(np.allclose(lp.remaining_route([[0,0],[1,0],[2,0]],[1.5,.1])[-1],[2,0]))
 def test_grid(self):
  g=np.zeros((100,100),int);p=[[3,3],[4,3]];self.assertTrue(lp.MapGuard(g,.08,[0,0],0).check(p));g[37,45]=100;self.assertFalse(lp.MapGuard(g,.08,[0,0],0).check(p));g[37,45]=-1;self.assertFalse(lp.MapGuard(g,.08,[0,0],0).check(p))
 def test_grid_edge(self):self.assertFalse(lp.MapGuard(np.zeros((100,100)),.08,[0,0],0).check([[.1,2],[.2,2]]))
 def test_resume_reject(self):
  with self.assertRaises(ValueError):lp.resume_stable({'status':'INDEPENDENT_OBSERVATIONS_INSUFFICIENT'}, {}, [])
if __name__=='__main__':unittest.main()
