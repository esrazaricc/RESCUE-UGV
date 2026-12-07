"""Offline tests; do not start ROS or send action goals."""
import ast
import json
import math
import unittest
from pathlib import Path
from fusion_policy import disagreement, known_route, recoverable, recovery_progress
from track_stage import anchor_for, transform
import numpy as np

BASE=Path(__file__).resolve().parent

class PolicyTests(unittest.TestCase):
    def test_v3_replay(self):
        rows=json.loads((BASE/'v3_guard_fixture.json').read_text())
        got=[disagreement(r['drift_m'],r['target_shift_m']) for r in rows]
        self.assertEqual(got,[('AERIAL_ODOM_DISAGREEMENT' in r['failures']) for r in rows])
        self.assertFalse(any(got[:-1]));self.assertTrue(got[-1])
        self.assertLess(rows[-1]['drift_m'],.15)
        self.assertGreater(rows[-1]['target_shift_m'],.15)
    def test_threshold(self):
        self.assertFalse(disagreement(.15,.15))
        self.assertTrue(disagreement(.151,0))
        self.assertTrue(disagreement(0,.151))
        self.assertTrue(disagreement(float('nan'),0))
    def test_unknown_footprint(self):
        self.assertFalse(known_route(dict(known_footprint_verified=False,unknown_footprint_samples=34,checked_points=62)))
        self.assertFalse(known_route(dict(known_footprint_verified=True,unknown_footprint_samples=1,checked_points=62)))
        self.assertFalse(known_route({}))
        self.assertTrue(known_route(dict(known_footprint_verified=True,unknown_footprint_samples=0,checked_points=62)))
    def test_recovery_fail_closed(self):
        self.assertTrue(recoverable(['AERIAL_ODOM_DISAGREEMENT'],0))
        self.assertTrue(recoverable(['AERIAL_ODOM_DISAGREEMENT'],1))
        self.assertFalse(recoverable(['AERIAL_ODOM_DISAGREEMENT'],2))
        self.assertFalse(recoverable(['AERIAL_ODOM_DISAGREEMENT','LIVE_GLOBAL_COSTMAP'],0))
        self.assertFalse(recoverable(['ODOM_PATH_DEVIATION'],0))
        self.assertFalse(recoverable([],0))
    def test_progress(self):
        self.assertTrue(recovery_progress(2,1.8,.25))
        self.assertFalse(recovery_progress(2,2.1,.25))
        self.assertFalse(recovery_progress(2,1.9,.25))
        self.assertFalse(recovery_progress(2,1.8,.1))
    def test_coordinate_anchor(self):
        xy=np.array([-12.441808026,-1.312957949]);o=np.array([.25786329,-.220198]);wy=-.64098366;oy=-.91451236
        T,Y=anchor_for(xy,wy,o,oy)
        np.testing.assert_allclose(transform(o,T,Y),xy,atol=1e-10)
        self.assertAlmostEqual(Y,wy-oy)
    def test_shorter_lever_arm(self):
        theta=math.radians(15.67)
        def shift(radius):return np.linalg.norm(transform([radius,0],[0,0],theta)-np.array([radius,0]))
        self.assertLess(shift(.6),shift(.9))
        # Shorter segments reduce sensitivity, but may still exceed the existing gate.
        self.assertGreater(shift(.6),.15)
    def test_preflight_branch_before_dispatch(self):
        source=(BASE/'track_stage.py').read_text();ast.parse(source)
        self.assertLess(source.index("emit('V5_PREFLIGHT_PASS_NO_MOTION'"),source.index('pending=follow.send_goal_async(g)'))
        self.assertIn("os.environ.get('RESCUE_PREFLIGHT_ONLY','1')",source)

if __name__=='__main__':unittest.main(verbosity=2)
