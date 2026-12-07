import copy, json, math, unittest, ast
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from stage_geometry import json_default
from mission_policy import final_verified
from track_stage import CostAudit
BASE=Path(__file__).parent
ROWS=json.loads((BASE/'test_v52_samples.json').read_text())
class V53(unittest.TestCase):
    def test_real_v52_replay(self):
        self.assertEqual(final_verified(ROWS),(True,0.0))
    def test_numpy_bool_json(self):
        s=json.dumps({'verified':np.bool_(True),'n':np.int64(4)},default=json_default,allow_nan=False)
        self.assertEqual(json.loads(s),{'verified':True,'n':4})
        self.assertIs(type(final_verified(ROWS)[0]),bool)
    def altered(self,path,value):
        rows=copy.deepcopy(ROWS);p=rows[-1]
        for k in path[:-1]:p=p[k]
        p[path[-1]]=value
        self.assertFalse(final_verified(rows)[0])
    def test_outside_stage(self):self.altered(['distance_m'],.201)
    def test_clearance_global(self):self.altered(['global_map','clearance_m'],1.139)
    def test_clearance_local(self):self.altered(['local_map','clearance_m'],1.149)
    def test_clearance_aerial(self):self.altered(['aerial_clearance_m'],1.269)
    def test_unknown(self):self.altered(['global_map','known'],False)
    def test_local_unknown(self):self.altered(['local_map','known'],False)
    def test_tf_stale(self):self.altered(['latest_tf_age_sim_s'],1.9)
    def test_costmap_stale(self):self.altered(['global_age_sim_s'],2.01)
    def test_duplicate_camera(self):self.altered(['stamp_ns'],ROWS[-2]['stamp_ns'])
    def test_duplicate_costmap(self):self.altered(['local_stamp_ns'],ROWS[-2]['local_stamp_ns'])
    def test_missing_sample(self):self.assertFalse(final_verified(ROWS[:-1])[0])
    def test_spread(self):self.altered(['world_xy'],[ROWS[-1]['world_xy'][0]+.06,ROWS[-1]['world_xy'][1]])
    def test_nonfinite(self):self.altered(['global_map','clearance_m'],math.inf)
    def test_map_replay(self):
        for k,frame in [('global','map'),('local','rescue_ugv/odom')]:
            with self.subTest(k=k),np.load(BASE/('test_final_'+k+'.npz')) as z:
                g=z['grid'];h,w=g.shape
                cm=NS(header=NS(frame_id=frame),metadata=NS(resolution=float(z['resolution']),size_x=w,size_y=h,origin=NS(position=NS(x=z['origin'][0],y=z['origin'][1]),orientation=NS(x=0,y=0,z=0,w=1))),data=g.ravel())
                audit=CostAudit(cm,frame);p=z['robot_xy'];self.assertTrue(audit.stop_ok(p));x,y=np.floor((p-audit.origin)/audit.res).astype(int);audit.grid[y,x]=255;self.assertFalse(audit.stop_ok(p))
    def test_fresh_only(self):
        s=(BASE/'track_stage.py').read_text();ast.parse(s);self.assertIn("if resume!='0':raise RuntimeError('V53_FRESH_SESSION_REQUIRED')",s);self.assertIn('NEAR_SPAWN_REQUIRED',s)
    def test_no_motion_verification(self):
        s=(BASE/'track_stage.py').read_text();tree=ast.parse(s);f=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='verify_final');self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('send_goal_async','publish','cancel_goal_async','set_parameters') for n in ast.walk(f)))
    def test_cancel_before_verify(self):
        s=(BASE/'track_stage.py').read_text();self.assertLess(s.index('wait(handle.cancel_goal_async(),5)'),s.index("verify_final('CANCELLED_LIVE_GLOBAL_COSTMAP')"));self.assertIn("terminal_mode and failure==['LIVE_GLOBAL_COSTMAP']",s)
    def test_tolerance_restore_and_final_gate(self):
        s=(BASE/'track_stage.py').read_text();self.assertIn('finally:restore()',s);self.assertIn('if preflight_only or old_tol is not None:return',s);sh=(BASE/'run.sh').read_text();self.assertIn('V53_STAGE_SENSOR_VERIFIED',sh);self.assertIn('FINAL_ODOM_STOP',sh);self.assertIn('V53_TOLERANCE_(RESTORED|UNCHANGED)',sh)
