import math,unittest
import numpy as np
from rescue_local_policy import MapGuard
from stop_region_policy import point_report
class StopRegion(unittest.TestCase):
    def setUp(self):
        g=np.zeros((100,100),dtype=int);g[:,0]=100;self.g=MapGuard(g,.05,[0,0],0)
    def test_single_point_pass_region_fails(self):
        p=[1.47,2.5];self.assertTrue(point_report(self.g,p)['verified']);self.assertIn('STOP_CLEARANCE',point_report(self.g,p,radius=.25)['reasons'])
    def test_safe_region(self):self.assertTrue(point_report(self.g,[2.5,2.5],radius=.25)['verified'])
    def test_standoff(self):self.assertIn('TARGET_STANDOFF',point_report(self.g,[2.5,2.5],[[4.5,2.5]],.25)['reasons'])
    def test_unknown(self):
        g=np.zeros((100,100),dtype=int);g[40:60,40:60]=-1;guard=MapGuard(g,.05,[0,0],0);self.assertIn('CELL_NOT_FREE',point_report(guard,[2.5,2.5])['reasons'])
    def test_outside(self):self.assertFalse(point_report(self.g,[-.1,1])['verified'])
    def test_point_matches_guard(self):
        for x in np.linspace(.4,3,40):
            p=[x,2.5];self.assertEqual(point_report(self.g,p)['verified'],self.g.check([p,p]))
    def test_disk_checked_conservatively(self):
        for x in np.linspace(1.3,3,30):
            p=np.array([x,2.5]);
            if point_report(self.g,p,radius=.25)['verified']:
                for a in np.linspace(0,2*math.pi,100):self.assertTrue(self.g.check([p+.25*np.array([math.cos(a),math.sin(a)])]*2))
if __name__=='__main__':unittest.main()
