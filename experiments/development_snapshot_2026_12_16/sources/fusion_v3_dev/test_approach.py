import unittest
import numpy as np
from rescue_verify_plan_approach import viewpoints, stage_minimum, route_standoff
class Test(unittest.TestCase):
    def plan(self, g, target, pose=(0,0,0)):
        d={};r=viewpoints(g,.08,[-4,-4],np.eye(2),pose,target,diagnostic=d);return r,d
    def test_far_approach(self):
        g=np.zeros((100,100),np.int8);r,d=self.plan(g,[9.87,0]);self.assertTrue(r);self.assertTrue(any(v['range_gain_m']>.5 for v in r));self.assertEqual(d['mode'],'STAGED_APPROACH');self.assertAlmostEqual(d['minimum_target_distance_m'],7.87);self.assertTrue(all(v['strict_known_route'] and v['clearance_threshold_m']==1.0 and v['obstacle_clearance_m']>=1.38 for v in r))
    def test_near_standoff(self):self.assertAlmostEqual(stage_minimum(3),2.85);self.assertEqual(stage_minimum(1.9),1.8)
    def test_unknown(self):
        r,d=self.plan(np.full((100,100),-1),[9.87,0]);self.assertFalse(r);self.assertEqual(d['reason'],'START_FAILS_KNOWN_OR_CLEARANCE')
    def test_obstacle_ray_soft_only_far(self):
        g=np.zeros((100,100),np.int8);g[:,80]=100
        r,d=self.plan(g,[9.87,0]);self.assertTrue(r);self.assertGreater(d['ray_blocked'],0);self.assertTrue(all(v['ray_blocked_proxy'] for v in r))
    def test_route_guard(self):self.assertFalse(route_standoff([[0,0],[3,0]],[9.87,0],7.87));self.assertTrue(route_standoff([[0,0],[1,0]],[9.87,0],7.87))
    def test_near_ray_rejected(self):
        g=np.zeros((100,100),np.int8);g[:,75]=100;r,d=self.plan(g,[3,0]);self.assertFalse(r);self.assertGreater(d['ray_blocked'],0)
if __name__=='__main__':unittest.main()
