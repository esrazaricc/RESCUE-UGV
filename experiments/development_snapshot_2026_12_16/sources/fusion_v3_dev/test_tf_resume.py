import unittest,tempfile,json
from pathlib import Path
from rescue_global_follow_resume import wait_stationary_tf,resume_state,check_resume
class TFError(Exception):pass
class FakeClock:
    def __init__(self):self.t=0
    def now(self):return self.t
    def sleep(self,dt):self.t+=dt
class Tests(unittest.TestCase):
    def test_delayed_tf(self):
        c=FakeClock()
        def probe():
            if c.t<.7:raise TFError('disconnected')
        wait_stationary_tf(lambda:True,probe,TFError,timeout=3,clock=c.now,sleep=c.sleep)
        self.assertGreaterEqual(c.t,1.2)
    def test_permanent_failure(self):
        c=FakeClock()
        def probe():raise TFError('disconnected')
        with self.assertRaisesRegex(RuntimeError,'STATIONARY_TF_NOT_READY'):
            wait_stationary_tf(lambda:True,probe,TFError,timeout=1,clock=c.now,sleep=c.sleep)
    def test_no_probe_if_not_idle(self):
        c=FakeClock()
        with self.assertRaisesRegex(RuntimeError,'NOT_IDLE'):
            wait_stationary_tf(lambda:False,lambda:self.fail('probe while moving'),TFError,timeout=1,clock=c.now,sleep=c.sleep)
    def test_stable_window_resets(self):
        c=FakeClock()
        def probe():
            if .2<c.t<.6:raise TFError('drop')
        wait_stationary_tf(lambda:True,probe,TFError,timeout=2,clock=c.now,sleep=c.sleep)
        self.assertGreaterEqual(c.t,1.1)
    def fixture(self,d):
        p=Path(d);(p/'capture').mkdir();(p/'capture/MAP_REPORT.json').write_text(json.dumps({'receipt_clock_ns':461200000000}))
        pos=[-.30056831797574657,4.51214783883412,1.3455010578573168];od=[-.2323233068010665,4.52326056675614,1.3594610578573163];world=[-13.129032960860203,3.27255882926546];anchor=[-8.567272672184213,10.728456263686159]
        prev=dict(status='PREFIX_REACHED',action_status=4,final_idle_verified=True,final_pose=pos,final_odom_pose=od,final_world_xy=world,target_world_xy=anchor)
        last=dict(status='EXECUTION_STOPPED',error='ConnectivityException: disconnected',checks=[],final_idle_verified=True,final_pose=pos,final_odom_pose=od,snapshot=d)
        return dict(status='EXECUTION_STOPPED',segments=[prev,last]),dict(anchor_world_xy=anchor,visited_world_xy=[[-12.811,-1.217],world])
    def test_resume_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            m,s=self.fixture(d);r=resume_state(m,s);g=r['resume_guard'];check_resume(g,g['pose'],g['odom'],462000000000)
            with self.assertRaisesRegex(RuntimeError,'RESUME_SESSION'):check_resume(g,g['pose'],g['odom'],1000000000)
            with self.assertRaisesRegex(RuntimeError,'RESUME_SESSION'):check_resume(g,[0,0,0],g['odom'],462000000000)
            with self.assertRaisesRegex(RuntimeError,'RESUME_SESSION'):check_resume(g,g['pose'],[0,0,0],462000000000)
    def test_reject_dispatched_or_unsafe(self):
        with tempfile.TemporaryDirectory() as d:
            m,s=self.fixture(d);m['segments'][-1]['goal']={}
            with self.assertRaisesRegex(RuntimeError,'RESUME_NOT_PRE_DISPATCH'):resume_state(m,s)
            del m['segments'][-1]['goal'];m['segments'][-1]['final_idle_verified']=False
            with self.assertRaisesRegex(RuntimeError,'RESUME_NOT_PRE_DISPATCH'):resume_state(m,s)
    def test_reject_mismatched_state(self):
        with tempfile.TemporaryDirectory() as d:
            m,s=self.fixture(d);s['anchor_world_xy']=[0,0]
            with self.assertRaisesRegex(RuntimeError,'RESUME_STATE_MISMATCH'):resume_state(m,s)
if __name__=='__main__':unittest.main()
