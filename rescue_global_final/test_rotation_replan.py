import unittest,copy,json,os,math
from pathlib import Path
from mission_rotation_policy import eligible,migrate_a4,rotation_state,MAX_ROTATION_REPLANS
from rescue_mission_runtime_a5 import check_resume

@unittest.skipUnless(os.environ.get('A5_EVIDENCE'),'recorded archive required')
class RotationReplay(unittest.TestCase):
    def setUp(self):
        p=Path(os.environ['A5_EVIDENCE']);self.m=json.loads((p/'MISSION_REPORT.json').read_text());self.state=json.loads((p/'STATE.json').read_text());self.r=self.m['segments'][-1]
        # Actual A4 map metadata not in small archive. Synthetic receipt clock for migration test only,
        # based on logged 772.8 s map timestamp; actual live loader requires original MAP_REPORT.
        self.meta={'receipt_clock_ns':773000000000,'map_chassis_xyz':self.r['start_pose'][:2]+[0.]}
        self.live=copy.deepcopy(self.r);self.live['guard'].update(causes=['TF_SHIFT'],remaining_map_verified=True,remaining_standoff_verified=True)
    def test_actual_cancel(self):self.assertTrue(eligible(self.r,'LOCAL_ROUTE_REPLAN',True,legacy=True))
    def test_actual_strict_missing_guard(self):self.assertFalse(eligible(self.r,'LOCAL_ROUTE_REPLAN',True))
    def test_actual_migration(self):
        s=migrate_a4(self.m,self.state,self.meta);self.assertEqual(s['visited_world_xy'],self.state['visited_world_xy']);self.assertEqual(s['anchor_world_xy'],self.r['target_world_xy']);self.assertEqual(s['deferred_world_xy'],self.r['deferred_world_xy']);self.assertEqual(s['rotation_replans'],1);g=s['resume_guard'];check_resume(g,g['pose'],g['odom'],g['clock_ns']+1)
    def test_live_policy(self):self.assertTrue(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_mixed_failure(self):self.live['guard']['causes'].append('MAP_GUARD');self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_bad_idle(self):self.live['final_idle_verified']=False;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_no_rotation(self):self.live['final_odom_pose']=self.live['start_odom_pose'];self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_wrong_action(self):self.live['action_status']=6;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_no_tf_violation(self):self.live['guard']['local_shift_m']=.15;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_wrong_reason(self):self.assertFalse(eligible(self.live,'PROGRESS_OR_TIME_BOUND',True))
    def test_bad_stop(self):self.live['final_stop_diagnostic']['obstacle_clearance_lower_m']=1.29;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_budget(self):self.assertRaises(ValueError,rotation_state,self.live,self.state,773000000000,MAX_ROTATION_REPLANS+1)
    def test_changed_session(self):self.meta['receipt_clock_ns']=1;self.assertRaises(ValueError,migrate_a4,self.m,self.state,self.meta)
    def test_wrong_history(self):self.state['visited_world_xy']=[[-100.,0.]];self.assertRaises(ValueError,migrate_a4,self.m,self.state,self.meta)
    def test_excess_travel(self):self.live['odometry_travel_m']=.11;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
    def test_disallowed_standoff(self):self.live['guard']['remaining_standoff_verified']=False;self.assertFalse(eligible(self.live,'LOCAL_ROUTE_REPLAN',True))
