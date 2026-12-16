import unittest, json, os
from pathlib import Path
import numpy as np
import rescue_recovery_policy as rp
from rescue_verify_plan_approach import stage_minimum

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.r={'status':'TARGET_TEMPORARILY_LOST','views':[{'action_status':5,'odometry_stopped_verified':True,'final_pose':[0.,0.,0.]}],'initial_map_xy_m':[8.,0.]}
        self.f={'stamp_ns':10,'result':{'stamp_ns':10,'tracking':{'pose_status':'ok','pose_lookup':'exact'},'sensor_status':dict(rgb='ok',thermal='ok',depth='ok')}}
    def test_resume(self):self.assertEqual(rp.resume_reference(self.r,self.f),([0.,0.,0.],10,[8.,0.]))
    def test_unresolved(self):
        self.r['views'][0]['odometry_stopped_verified']=False
        with self.assertRaises(ValueError):rp.resume_reference(self.r,self.f)
    def test_stamp(self):
        self.f['result']['stamp_ns']=9
        with self.assertRaises(ValueError):rp.resume_reference(self.r,self.f)
    def test_health(self):
        self.assertTrue(rp.valid_feed(self.f));self.f['result']['sensor_status']['depth']='missing';self.assertFalse(rp.valid_feed(self.f))
    def test_ranking(self):
        a=dict(score=10,travel_yaw=1.57);b=dict(score=8,travel_yaw=0.)
        self.assertEqual(rp.rank_views([a,b],[0,0,0],[8,0])[0],b)
    def test_recorded(self):
        path=os.getenv('RECOVERY_TEST_RECORD');
        if not path:self.skipTest('Set RECOVERY_TEST_RECORD for recorded grid')
        p=Path(path);r=json.loads((p/'VERIFY_REPORT.json').read_text());f=json.loads((p/'LIVE_TRACK.json').read_text());pose,stamp,target=rp.resume_reference(r,f)
        z=np.load(p/'VIEW_GRID_01.npz');d={};g=rp.plan_views(z['grid'],float(z['resolution']),z['origin'],z['rotation'],pose,target,[pose[:2]],d)
        self.assertTrue(g); self.assertTrue(all(x['strict_known_route'] and x['clearance_threshold_m']==1 and x['max_route_length_m']==2.5 for x in g));self.assertTrue(all(rp.distance((x['x'],x['y']),target)>=stage_minimum(rp.distance(pose,target)) for x in g)); print('RECORDED_RECOVERY_CANDIDATES',len(g),'TOP',g[0])
if __name__=='__main__':unittest.main(verbosity=2)
