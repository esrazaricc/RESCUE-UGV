import copy,json,math,unittest,ast
from pathlib import Path
from mission_progress_policy import classify,resume_success_with_residual,CONTINUE
from rescue_mission_runtime import check_resume, wait_stationary_tf

HERE=Path(__file__).parent
class MissionTests(unittest.TestCase):
    def fixture(self):
        m=json.loads((HERE/'RECORDED_NAV_REPLAY.json').read_text());p,r=m['segments'];r['start_odom_pose']=p['final_odom_pose'];p['start_odom_pose']=[0.,0.,0.]
        # Reconstruct only expected old state from the recorded first result; not a live state file.
        s={'anchor_world_xy':p['target_world_xy'],'visited_world_xy':[p['start_world_xy'],p['final_world_xy']]}
        return m,s,p,r
    def test_recorded_first_success(self):
        m,s,p,r=self.fixture();self.assertEqual(classify(p,None,True),'PREFIX_REACHED')
    def test_recorded_second_success_residual(self):
        m,s,p,r=self.fixture();self.assertAlmostEqual(math.dist(r['final_pose'][:2],[r['goal']['x'],r['goal']['y']]),.18248,places=4);self.assertEqual(classify(r,None,True),'NAV_SUCCEEDED_REPLAN_REQUIRED')
    def test_stop_zone_not_verified(self):
        m,s,p,r=self.fixture();self.assertEqual(classify(r,None,False),'FINAL_STOP_ZONE_UNVERIFIED')
    def test_idle_failure(self):
        m,s,p,r=self.fixture();r['final_idle_verified']=False;self.assertEqual(classify(r,None,True),'STOP_SESSION_REQUIRED')
    def test_route_failure(self):
        m,s,p,r=self.fixture();r['route_safety']['minimum_clearance_m']=.99;self.assertEqual(classify(r,None,True),'ROUTE_EVIDENCE_UNVERIFIED')
    def test_unknown_failure(self):
        m,s,p,r=self.fixture();r['route_safety']['known_footprint_verified']=False;self.assertNotIn(classify(r,None,True),CONTINUE)
    def test_no_motion(self):
        m,s,p,r=self.fixture();r['final_odom_pose']=r['start_odom_pose'];self.assertEqual(classify(r,None,True),'NO_PHYSICAL_PROGRESS')
    def test_nav_abort_not_success(self):
        m,s,p,r=self.fixture();r['action_status']=6;r['action_error_code']=105;self.assertEqual(classify(r,None,True),'PREFIX_NOT_REACHED')
    def test_cancel_replan(self):
        m,s,p,r=self.fixture();r['action_status']=5;self.assertEqual(classify(r,'LOCAL_ROUTE_REPLAN',True),'PREFIX_REPLAN_AFTER_MOTION')
    def test_migrate_actual_report(self):
        m,s,p,r=self.fixture();v=resume_success_with_residual(m,s,286800000000);self.assertEqual(v['anchor_world_xy'],r['target_world_xy']);self.assertEqual(v['visited_world_xy'][-1],r['final_world_xy']);self.assertEqual(len(v['visited_world_xy']),3);check_resume(v['resume_guard'],r['final_pose'],r['final_odom_pose'],300000000000)
    def test_migrate_reject_changed_target(self):
        m,s,p,r=self.fixture();s['anchor_world_xy']=[0,0];self.assertRaises(ValueError,resume_success_with_residual,m,s,286800000000)
    def test_migrate_reject_unsafe(self):
        m,s,p,r=self.fixture();r['final_idle_verified']=False;self.assertRaises(ValueError,resume_success_with_residual,m,s,286800000000)
    def test_migrate_reject_reset_clock(self):
        m,s,p,r=self.fixture();v=resume_success_with_residual(m,s,286800000000);self.assertRaises(RuntimeError,check_resume,v['resume_guard'],r['final_pose'],r['final_odom_pose'],10)
    def test_migrate_reject_pose_change(self):
        m,s,p,r=self.fixture();v=resume_success_with_residual(m,s,286800000000);self.assertRaises(RuntimeError,check_resume,v['resume_guard'],[0,0,0],r['final_odom_pose'],300000000000)
    def test_source_runtime_not_recreated(self):
        t=ast.parse((HERE/'rescue_mission_runtime.py').read_text());f={n.name:n for n in t.body if isinstance(n,ast.FunctionDef)};self.assertNotIn('SearchNode()',ast.unparse(f['segment']));self.assertEqual(ast.unparse(f['main']).count('runtime = Runtime()'),1);self.assertNotIn('Popen',ast.unparse(f['main']))
    def test_source_exclusive_request_not_subscribed(self):
        t=ast.parse((HERE/'rescue_mission_runtime.py').read_text());runtime=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name=='Runtime');a=next(n for n in ast.walk(runtime) if isinstance(n,ast.Assign) and any(ast.unparse(x)=='self.cmd_topics' for x in n.targets));self.assertNotIn('/rescue_ugv/cmd_vel_request',ast.literal_eval(a.value))
    def test_stationary_wait(self):
        t=[0.];calls=[0]
        def clock():return t[0]
        def sleep(x):t[0]+=x
        def probe():calls[0]+=1
        wait_stationary_tf(lambda:t[0]>=.3,probe,ValueError,timeout=2,stable=.5,clock=clock,sleep=sleep);self.assertGreaterEqual(t[0],.8)
    def test_no_victim_arrival_from_outcomes(self):
        m,s,p,r=self.fixture();self.assertEqual(r['arrived_count'],0);self.assertFalse(r['semantic_confirmed']);self.assertNotIn('ARRIVED',classify(r,None,True))
if __name__=='__main__':unittest.main()
