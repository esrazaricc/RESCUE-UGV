import unittest,copy
from verify68 import evaluate,replay
from pathlib import Path

def frame(t,dup=False,state='MULTI_OBSERVATION_CONFIRMED',valid=False):
    return dict(stamp_ns=t,duplicate=dup,targets=[dict(target_id='T1',state=state,observed_this_frame=True,verification={'confirmed':True},identity={'status':'STABLE'},image={'stamp_ns':t,'thermal_support':True,'rgb_confidence':.8,'sensors':['rgb','thermal','depth']},position={'estimated_center':{'odom':{'frame_id':'rescue_ugv/odom','stamp_ns':t,'xyz_m':[1.,2.,0.],'measured_this_frame':True}}},position_map_m={'map_status':'VALID' if valid else 'UNVALIDATED','reliable':valid,'validation':{'validated':valid}})])
class Tests(unittest.TestCase):
    def result(self,rs,cut=0,now=None):return evaluate(rs,cut,now)['tracks'][0]
    def test_old(self):self.assertEqual(self.result([frame(1),frame(2)],2)['state'],'REOBSERVE_REQUIRED')
    def test_duplicate(self):self.assertEqual(self.result([frame(1),frame(2,True)])['fresh_confirmed_frames'],1)
    def test_map_unvalidated(self):self.assertEqual(self.result([frame(1),frame(2)])['state'],'LOCALIZATION_REVIEW_REQUIRED')
    def test_plan_review_not_permission(self):
        r=self.result([frame(1,valid=True),frame(2,valid=True)]);self.assertEqual(r['state'],'SUPERVISOR_PLAN_REVIEW_REQUIRED');self.assertFalse(r['motion_authorized'])
    def test_lost(self):self.assertEqual(self.result([frame(1),frame(2),frame(3,state='LOST_TEMPORARY')])['state'],'REOBSERVE_REQUIRED')
    def test_stale(self):self.assertEqual(self.result([frame(1),frame(2)],now=3_000_000_000)['fresh_confirmed_frames'],0)
    def test_clock_reset(self):
        with self.assertRaises(ValueError):evaluate([frame(2),frame(1)],0)
    def test_inconsistent(self):
        a,b=frame(1),frame(2);b['targets'][0]['position']['estimated_center']['odom']['xyz_m']=[9,2,0];self.assertEqual(self.result([a,b])['state'],'REOBSERVE_REQUIRED')
    def test_real_v67(self):
        f=Path(__file__).resolve().parent/'runs/view67_20261214_235408'
        if not f.exists():self.skipTest('V67 log not available')
        r=replay(f);self.assertEqual(r['processed'],195);self.assertEqual(r['duplicate_frames'],171);self.assertEqual(r['tracks'][0]['historical_confirmed_frames'],5);self.assertEqual(r['tracks'][0]['fresh_confirmed_frames'],0)
if __name__=='__main__':unittest.main()
