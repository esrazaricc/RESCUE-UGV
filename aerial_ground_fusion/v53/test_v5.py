import unittest, json, math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from track_stage import CostAudit,rot
from v5_policy import candidates,resume_match
from stage_geometry import candidate,clearance,check_path
from localize import route_preview
BASE=Path(__file__).parent
CP=json.loads((BASE/'resume_checkpoint_v5_fixture.json').read_text())

def audit_fixture():
    with np.load(BASE/'test_segment14_global.npz') as z:
        grid=z['grid'];res=float(z['resolution']);origin=z['origin'];xy=z['robot_xy'];theta=float(z['robot_yaw'])-CP['heading']
    m=NS(resolution=res,size_x=grid.shape[1],size_y=grid.shape[0],origin=NS(position=NS(x=origin[0],y=origin[1]),orientation=NS(x=0,y=0,z=0,w=1)))
    a=CostAudit(NS(header=NS(frame_id='map'),metadata=m,data=grid.ravel()))
    return a,lambda p:xy+rot(theta)@(np.asarray(p)-CP['xy'])
class V5(unittest.TestCase):
    def test_resume(self):
        self.assertTrue(resume_match(CP,CP['xy'],CP['heading']+math.pi,CP['odom_xy'],CP['odom_yaw'],CP['stamp_ns']+1))
    def test_resume_reject_reset(self):
        self.assertFalse(resume_match(CP,CP['xy'],CP['heading'],CP['odom_xy'],CP['odom_yaw'],1))
    def test_resume_reject_motion(self):
        self.assertFalse(resume_match(CP,CP['xy'],CP['heading'],[0,0],CP['odom_yaw'],CP['stamp_ns']+1))
        self.assertFalse(resume_match(CP,[0,0],CP['heading'],CP['odom_xy'],CP['odom_yaw'],CP['stamp_ns']+1))
    def test_resume_reject_heading(self):
        self.assertFalse(resume_match(CP,CP['xy'],CP['heading']+.3,CP['odom_xy'],CP['odom_yaw'],CP['stamp_ns']+1))
    def test_old_goal_rejected(self):
        a,f=audit_fixture();self.assertFalse(a.stop_ok(f(candidate['endpoint_xy'])))
    def test_candidate_replay(self):
        a,f=audit_fixture();cur=np.array(CP['xy']);end=np.array(candidate['endpoint_xy']);path=route_preview(cur)['path_world_xy'];rows=candidates(cur,end,path)
        good=[p for p in rows if a.stop_ok(f(p))];self.assertEqual(len(good),10)
        np.testing.assert_allclose(good[0],[-9.76,-5.92],atol=1e-6)
        self.assertTrue(all(clearance(p)>=1.27 and check_path([cur,p]) for p in good))
        self.assertTrue(a.verify([f(cur),f(good[0])])[0])
    def test_unknown_rejected(self):
        a,f=audit_fixture();p=f(CP['xy']);x,y=np.floor((p-a.origin)/a.res).astype(int);a.grid[y,x+2]=255
        self.assertFalse(a.known_at(p));self.assertFalse(a.stop_ok(p));self.assertFalse(a.verify([p,p])[0])
    def test_preflight_before_dispatch(self):
        s=(BASE/'track_stage.py').read_text();self.assertLess(s.index("emit('V5_PREFLIGHT_PASS_NO_MOTION'"),s.index('pending=follow.send_goal_async(g)'))
if __name__=='__main__':unittest.main(verbosity=2)
