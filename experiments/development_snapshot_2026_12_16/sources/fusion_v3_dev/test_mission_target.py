import unittest,copy,os,json
from pathlib import Path
from mission_target_policy import ordered_plans,deferred_after_attempt,same_target_no_progress,migrate_blocked
from rescue_mission_runtime_a4 import check_resume

class TargetPolicyTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{'frame_local_id':i,'world_xy_m':[x,0.]} for i,x in [('A01',1.),('A02',10.),('A03',20.)]]
        self.plans=[{'id':i,'hypothesis_length_m':l,'goals':[]} for i,l in [('A02',32.),('A01',10.),('A03',19.)]]
    def test_active_then_cost(self):
        self.assertEqual([r['id'] for r in ordered_plans(self.plans,self.rows,[10.,0.])],['A02','A01','A03'])
    def test_fresh(self):
        self.assertEqual([r['id'] for r in ordered_plans(self.plans,self.rows,None)],['A01','A03','A02'])
    def test_ambiguous_identity(self):
        r=copy.deepcopy(self.rows);r[1]['world_xy_m']=[1.1,0.];self.assertRaises(ValueError,ordered_plans,self.plans,r,[1.,0.])
    def test_missing_identity(self):self.assertRaises(ValueError,ordered_plans,self.plans,self.rows,[100.,0.])
    def test_duplicate_plan(self):self.assertRaises(ValueError,ordered_plans,self.plans+self.plans,self.rows,None)
    def test_defer_without_arrival(self):
        self.assertEqual(deferred_after_attempt([], [1.,0.], [20.,0.], [[1.,0.]]),[[1.,0.]])
    def test_reactivate(self):
        self.assertEqual(deferred_after_attempt([[1.,0.]], [20.,0.], [1.,0.], [[20.,0.]]),[[20.,0.]])
    def test_cost_comparison_target_specific(self):
        rows=[dict(status='PREFIX_REACHED',target_world_xy=[1.,0.],hypothesis_length_m=x) for x in [10.,10.1,10.2]]
        self.assertTrue(same_target_no_progress(rows));rows[-1]['target_world_xy']=[20.,0.];self.assertFalse(same_target_no_progress(rows))
    def test_cost_progress(self):
        rows=[dict(status='PREFIX_REACHED',target_world_xy=[1.,0.],hypothesis_length_m=x) for x in [10.,9.,8.]];self.assertFalse(same_target_no_progress(rows))

@unittest.skipUnless(os.environ.get('A4_REPLAY_DIR'),'actual archive extraction required')
class ActualEvidenceTests(unittest.TestCase):
    def setUp(self):
        p=Path(os.environ['A4_REPLAY_DIR']);self.m=json.loads((p/'MISSION_REPORT.json').read_text());self.s=json.loads((p/'STATE.json').read_text());self.meta=json.loads((p/'snapshot_01/capture/MAP_REPORT.json').read_text())
    def test_real_migration(self):
        x=migrate_blocked(self.m,self.s,self.meta);self.assertEqual(x['visited_world_xy'],self.s['visited_world_xy']);self.assertEqual(x['anchor_world_xy'],self.s['anchor_world_xy']);g=x['resume_guard'];check_resume(g,g['pose'],g['odom'],g['clock_ns']+1)
    def test_unsafe_prior(self):
        self.m['segments'][-2]['final_stop_zone_verified']=False;self.assertRaises(ValueError,migrate_blocked,self.m,self.s,self.meta)
    def test_movement_dispatch_rejected(self):
        self.m['segments'][-1]['goal']={'x':1};self.assertRaises(ValueError,migrate_blocked,self.m,self.s,self.meta)
    def test_changed_pose(self):
        self.m['segments'][-1]['final_pose'][0]+=.3;self.assertRaises(ValueError,migrate_blocked,self.m,self.s,self.meta)
    def test_clock_reset(self):
        self.meta['receipt_clock_ns']=1;self.assertRaises(ValueError,migrate_blocked,self.m,self.s,self.meta)
    def test_previous_action_abort(self):
        self.m['segments'][-2]['action_status']=6;self.assertRaises(ValueError,migrate_blocked,self.m,self.s,self.meta)
    def test_live_guard_clock(self):
        x=migrate_blocked(self.m,self.s,self.meta);g=x['resume_guard'];self.assertRaises(RuntimeError,check_resume,g,g['pose'],g['odom'],1)

if __name__=='__main__':unittest.main()
