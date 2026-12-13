import math, unittest, json, pathlib, copy
from staging_heading_policy import arrival_heading, angle, recover_progress_abort
class StagingTests(unittest.TestCase):
    def test_reverse_goal(self):self.assertAlmostEqual(angle(arrival_heading([(0,0),(-1,-1),(-1,-1)])-math.pi/4),math.pi)
    def test_short_final_segment(self):self.assertAlmostEqual(arrival_heading([(0,0),(1,0),(1.01,0)]),0)
    def test_wrap(self):self.assertAlmostEqual(angle(-math.pi+.1-(math.pi-.1)),.2)
    def test_short_rejected(self):
        with self.assertRaises(ValueError):arrival_heading([(0,0),(.01,0)])
    def test_invalid_rejected(self):
        with self.assertRaises(ValueError):arrival_heading([(0,0),(float('nan'),1)])
    def fixture(self):
        r={'status':'PREFIX_NOT_REACHED','action_status':6,'action_error_code':105,'final_idle_verified':True,'error':None,'arrived_count':0,'semantic_confirmed':False,'route_safety':{'known_footprint_verified':True,'escape_used':False,'minimum_clearance_m':1.2},'goal':{'x':1.,'y':0.,'strict_known_route':True},'final_pose':[.95,0,0],'final_odom_pose':[.95,0,0],'final_world_xy':[.95,0],'target_world_xy':[10,0],'start_world_xy':[0,0],'net_motion_m':.95};return {'status':r['status'],'segments':[r]},{'anchor_world_xy':[10,0],'visited_world_xy':[[0,0]]}
    def test_recovery_keeps_history(self):
        m,s=self.fixture();a=recover_progress_abort(m,s,10);self.assertEqual(a['visited_world_xy'],[[0,0],[.95,0]]);self.assertEqual(a['resume_guard']['clock_ns'],10)
    def test_wrong_error(self):
        m,s=self.fixture();m['segments'][0]['action_error_code']=106
        with self.assertRaises(ValueError):recover_progress_abort(m,s,10)
    def test_not_idle(self):
        m,s=self.fixture();m['segments'][0]['final_idle_verified']=False
        with self.assertRaises(ValueError):recover_progress_abort(m,s,10)
    def test_far(self):
        m,s=self.fixture();m['segments'][0]['final_pose']=[0,0,0]
        with self.assertRaises(ValueError):recover_progress_abort(m,s,10)
    def test_wrong_anchor(self):
        m,s=self.fixture();s['anchor_world_xy']=[11,0]
        with self.assertRaises(ValueError):recover_progress_abort(m,s,10)
if __name__=='__main__':unittest.main()
