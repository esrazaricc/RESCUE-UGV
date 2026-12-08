import unittest,math
from recovery import recoverable,motion_audit
class RecoveryTest(unittest.TestCase):
    def test_stale_global_only(self):
        self.assertTrue(recoverable(RuntimeError('STALE global wall=3.107s sim=1.032s'),True,False,0))
        for e in ('STALE lidar wall=3','STALE_TF map','LIVE_MAP_CLEARANCE','SPIN_DRIFT','STALE global missing'):
            self.assertEqual(recoverable(RuntimeError(e),True,False,0),e=='STALE global missing')
    def test_verified_stop(self):
        self.assertFalse(recoverable(RuntimeError('STALE global wall=3'),False,False,0))
        self.assertFalse(recoverable(RuntimeError('STALE global wall=3'),True,True,0))
    def test_bounded(self):
        self.assertTrue(recoverable(RuntimeError('STALE global wall=3'),True,False,2))
        self.assertFalse(recoverable(RuntimeError('STALE global wall=3'),True,False,3))
    def test_pose_transform(self):
        a=motion_audit([2,3,math.pi/2],[0,0,0],[1,0,-math.pi/4],[2,4,math.pi/4]);self.assertAlmostEqual(a['position_difference_m'],0);self.assertAlmostEqual(a['yaw_difference_deg'],0)
    def test_pose_error(self):
        a=motion_audit([0,0,0],[0,0,0],[0,0,-math.pi/2],[0,0,-math.pi/3]);self.assertAlmostEqual(a['yaw_difference_deg'],30)
if __name__=='__main__':unittest.main()
