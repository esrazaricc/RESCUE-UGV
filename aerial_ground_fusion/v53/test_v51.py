import unittest,json
from pathlib import Path
import numpy as np
from terminal_policy import terminal_candidates,terminal_verified
from v5_policy import resume_match
from stage_geometry import candidate,clearance,check_path
from localize import route_preview
P=Path(__file__).parent
CP=json.loads((P/'test_v51_checkpoint.json').read_text())
class V51(unittest.TestCase):
    def test_latest_checkpoint(self):
        self.assertEqual(CP['completed_step'],14)
        self.assertEqual(CP['replans_used'],1)
        self.assertTrue(resume_match(CP,CP['xy'],CP['heading'],CP['odom_xy'],CP['odom_yaw'],CP['stamp_ns']+1))
    def test_old_checkpoint_rejected(self):
        old=json.loads((P/'resume_checkpoint_v5_fixture.json').read_text());self.assertFalse(resume_match(CP,old['xy'],old['heading'],old['odom_xy'],old['odom_yaw'],old['stamp_ns']))
    def test_short_candidates(self):
        c=np.array(CP['xy']);e=np.array(candidate['endpoint_xy']);rows=terminal_candidates(c,e,route_preview(c)['path_world_xy'])
        self.assertTrue(any(np.allclose(q,[-9.76,-5.92]) for q in rows))
        self.assertTrue(all(.10<=np.linalg.norm(q-c)<=.60 and np.linalg.norm(q-e)<=.20 and clearance(q)>=1.27 and check_path([c,q]) for q in rows))
    def test_old_result_not_success(self):
        self.assertFalse(terminal_verified(4,0,.128512,.2802476,True))
    def test_short_success_only_inside_safe_region(self):
        self.assertTrue(terminal_verified(4,0,.04,.18,True))
        self.assertFalse(terminal_verified(4,0,.04,.18,False))
        self.assertFalse(terminal_verified(4,0,.04,.201,True))
        self.assertFalse(terminal_verified(5,0,.04,.18,True))
        self.assertFalse(terminal_verified(4,1,.04,.18,True))
    def test_live_gates_retained(self):
        s=(P/'track_stage.py').read_text();self.assertIn('disp<.15',s);self.assertIn('audit().stop_ok(transform(oo,tt,yy))',s);self.assertIn('PREFLIGHT_LIVE_MAP_FAIL',s)
