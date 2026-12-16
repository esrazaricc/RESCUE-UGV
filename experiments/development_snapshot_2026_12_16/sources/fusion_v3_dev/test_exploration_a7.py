import unittest,copy,json,math,os
from pathlib import Path
import numpy as np
from mission_partial_policy import *
from mission_exploration_policy import visible_frontier,frontier_plans,conservative_plans
from rescue_mission_runtime_a7 import check_resume
from replay_a7 import replay

class A6Actual(unittest.TestCase):
    def setUp(self):
        x=json.loads(Path(__file__).with_name('A6_SHORT_TRANSIT_FIXTURE.json').read_text());self.m=x['mission'];self.s=x['state'];self.meta=x['meta'];self.r=self.m['segments'][-1]
    def test_recorded_migration(self):
        o=migrate_a6(self.m,self.s,self.meta);self.assertEqual(o['migration'],PARTIAL);self.assertEqual(o['rotation_replans'],4);self.assertEqual(o['visited_world_xy'],self.s['visited_world_xy']);self.assertEqual(o['short_transit_checkpoint'],self.r['final_world_xy']);self.assertEqual(o['resume_guard']['odom'],self.r['final_odom_pose']);self.assertEqual(o['anchor_world_xy'],self.s['anchor_world_xy']);g=o['resume_guard'];check_resume(g,g['pose'],g['odom'],g['clock_ns']+1)
    def test_unsafe_stop(self):self.r['final_stop_diagnostic']['obstacle_clearance_lower_m']=1.299;self.assertFalse(partial_ok(self.r))
    def test_mixed_cause(self):self.r['guard']['causes'].append('MAP_GUARD');self.assertFalse(partial_ok(self.r))
    def test_bad_action(self):self.r['action_status']=6;self.assertFalse(partial_ok(self.r))
    def test_unverified_idle(self):self.r['final_idle_verified']=False;self.assertFalse(partial_ok(self.r))
    def test_unsafe_standoff(self):self.r['guard']['remaining_standoff_verified']=False;self.assertFalse(partial_ok(self.r))
    def test_no_motion(self):self.r['final_odom_pose']=self.r['start_odom_pose'];self.assertFalse(partial_ok(self.r))
    def test_large_motion(self):self.r['final_odom_pose'][0]+=1.;self.assertFalse(partial_ok(self.r))
    def test_excess_travel(self):self.r['odometry_travel_m']=.41;self.assertFalse(partial_ok(self.r))
    def test_prior_pose_changed(self):self.s['resume_guard']['pose'][0]+=1.;self.assertRaises(ValueError,migrate_a6,self.m,self.s,self.meta)
    def test_prior_clock(self):self.meta['receipt_clock_ns']=1;self.assertRaises(ValueError,migrate_a6,self.m,self.s,self.meta)
    def test_budget(self):self.s['rotation_replans']=6;self.assertRaises(ValueError,migrate_a6,self.m,self.s,self.meta)
    def test_session_guard(self):o=migrate_a6(self.m,self.s,self.meta);g=o['resume_guard'];self.assertRaises(RuntimeError,check_resume,g,g['pose'],g['odom'],1)

class Frontier(unittest.TestCase):
    def test_occlusion(self):
        g=np.zeros((80,80),dtype=int);g[:,45]=100;g[:,46:]=-1;self.assertEqual(visible_frontier(g,.1,(40,40)),set())
    def test_first_unknown(self):
        g=np.zeros((80,80),dtype=int);g[:,45:]=-1;v=visible_frontier(g,.1,(40,40));self.assertTrue(v);self.assertTrue(all(x==45 for y,x in v))
    def test_no_unknown(self):self.assertEqual(visible_frontier(np.zeros((30,30)),.1,(15,15)),set())
    def test_blocked_origin(self):self.assertEqual(visible_frontier(np.full((30,30),100),.1,(15,15)),set())
    def test_range(self):
        g=np.zeros((100,100),dtype=int);g[:,70:]=-1;self.assertEqual(visible_frontier(g,.1,(50,50),1.),set())
    def test_frontier_candidate(self):
        g=np.zeros((100,100),dtype=int);g[:,80:]=-1;rows=[dict(frame_local_id='A01',candidate_map_xy_m=[20.,20.])];r,d=frontier_plans(g,.1,[0.,0.],np.eye(2),[3.,5.,0.],rows,[]);self.assertTrue(r);self.assertTrue(all(x['goals'][0]['predicted_new_frontier_cells']>=5 and x['guide_mode']=='VISIBLE_FRONTIER' and x['hypothesis_length_m'] is None for x in r))
    def test_no_conservative_guide(self):
        report=dict(results=[dict(mode='AERIAL_FLOOR_OR_SLAM',profile='CURRENT_PADDED_NAV2',targets=[dict(id='A03',xy_m=[5.,5.],near_with_stop_rule=False,path_xy_heading=[[1.,1.],[5.,5.]])])]);self.assertEqual(conservative_plans(None,None,None,None,None,report),[])

@unittest.skipUnless(os.environ.get('A7_REPLAY_DIR'),'actual archived map needed')
class ArchivedMap(unittest.TestCase):
    def test_actual_map(self):
        r=replay(Path(os.environ['A7_REPLAY_DIR']));self.assertEqual([x['id'] for x in r['conservative']],['A01']);self.assertEqual(len(r['conservative'][0]['goals']),5);self.assertTrue(all(x['offline_grid_path_guard'] for x in r['conservative'][0]['goals']));self.assertEqual(r['frontier_diagnostic']['selected'],0)
if __name__=='__main__':unittest.main()
