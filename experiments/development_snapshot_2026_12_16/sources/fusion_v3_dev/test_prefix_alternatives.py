import unittest, tempfile, json, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rescue_prefix_alternatives import rank_known,alternatives
from rescue_global_follow_alternative import resume_state,check_resume
from rescue_heading_audit import lattice

class AlternativeTests(unittest.TestCase):
    def fixture(self):
        g=np.zeros((100,100),dtype=int);g[:4,:]=100;g[-4:,:]=100;g[:,:4]=100;g[:,-4:]=100
        yy,xx=np.indices(g.shape);cost=np.broadcast_to((100-xx)[None]*.2,(8,100,100)).copy()
        return g,cost
    def run_rank(self,g,cost,visited=(),pose=(2.,5.,0.)):
        return rank_known(g,.1,[0,0],np.eye(2),pose,[[9.5,5.]],visited,[.05,.05],.1,cost,16.)
    def test_known_alternatives_and_history(self):
        g,c=self.fixture();a,diag=self.run_rank(g,c);self.assertTrue(a);self.assertTrue(all(v['strict_known_route'] for v in a));self.assertGreater(diag['forward_candidates'],0)
        visited=[[v['x'],v['y']] for v in a];b,diag=self.run_rank(g,c,visited);self.assertGreater(diag['history_rejected'],0);self.assertTrue(b);self.assertTrue(all(np.linalg.norm(np.array([v['x'],v['y']])-q)>=.45-1e-9 for v in b for q in visited))
    def test_unknown_wall_not_crossed(self):
        g,c=self.fixture();g[:,40:42]=-1;a,d=self.run_rank(g,c);self.assertTrue(a);self.assertTrue(all(v['x']<4 for v in a))
    def test_invalid_start(self):
        g,c=self.fixture();g[50,20]=-1;a,d=self.run_rank(g,c);self.assertFalse(a);self.assertFalse(d['start_allowed'])
    def test_no_global_cost(self):
        g,c=self.fixture();c[:]=np.inf;a,d=self.run_rank(g,c);self.assertFalse(a);self.assertGreater(d['cost_unavailable'],0)
    def test_frontier_detour_bounded(self):
        g,c=self.fixture();g[:,65:]=-1;c[:]=17.;a,d=self.run_rank(g,c);self.assertTrue(a);self.assertTrue(all(v['selection_mode']=='FRONTIER_DETOUR' for v in a));c[:]=30.;a,d=self.run_rank(g,c);self.assertFalse(a)
    def test_graph_return_compatible(self):
        g=np.ones((20,20),bool);r=lattice(g,.15,.15,.1,(10,10),0.,return_graph=True);self.assertIsNotNone(r);self.assertEqual(len(r),4);self.assertEqual(r[3].shape,(3200,3200))
    def test_resume_current_no_motion(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'capture').mkdir();(p/'capture/MAP_REPORT.json').write_text(json.dumps({'receipt_clock_ns':678200000000}));pos=[-.30056831797574657,4.51214783883412,1.3455010578573166];od=[-.2323233068010665,4.52326056675614,1.3594610578573163];anchor=[-8.567272672184213,10.728456263686159];state={'anchor_world_xy':anchor,'visited_world_xy':[[-12.811,-1.217],[-13.129,3.272]],'resume_guard':{'pose':pos,'odom':od,'clock_ns':461200000000}}
            last=dict(status='NO_VERIFIED_FORWARD_PREFIX',final_idle_verified=True,checks=[],error=None,snapshot=d,final_pose=pos,final_odom_pose=od);m=dict(status=last['status'],segments=[last]);new=resume_state(m,state);self.assertEqual(new['anchor_world_xy'],anchor);self.assertEqual(new['resume_guard']['clock_ns'],678200000000);check_resume(new['resume_guard'],pos,od,679000000000)
            last['goal']={};self.assertRaises(RuntimeError,resume_state,m,state)
    @unittest.skipUnless(os.getenv('RESCUE_REPLAY_DIR'),'no replay')
    def test_real_initial_alternative(self):
        p=Path(os.environ['RESCUE_REPLAY_DIR']);reg=json.loads((p/'REGISTRATION_GEOMETRY_V1_REPORT.json').read_text());rows=json.loads((p/'AERIAL_MAP_PREVIEW.json').read_text())['candidates'];z=np.load(p/'capture/SLAM_MAP.npz');meta=json.loads((p/'capture/MAP_REPORT.json').read_text());rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];pose=meta['map_chassis_xyz'][:2]+[float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])];goals,diag=alternatives(p,reg,z['grid'],float(z['resolution']),z['origin_xyz'][:2],rot,pose,rows,rows[0],[]);print('REAL_ALTERNATIVE_DIAG',diag);self.assertTrue(goals);self.assertTrue(all(v['strict_known_route'] for v in goals))
if __name__=='__main__':unittest.main()
