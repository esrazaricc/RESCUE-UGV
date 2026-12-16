import copy,unittest
import numpy as np
from rescue_verify_plan import current_targets, confirmed, viewpoints, route_standoff
from rescue_verify_candidate import reference


def feed(dup=False):
    t=dict(target_id='T1',state='RGB_THERMAL',observed_this_frame=not dup,motion_authorized=False,position={'estimated_center':{'odom':{'frame_id':'rescue_ugv/odom','xyz_m':[3.,0.,.3]}}},image={'sensors':['rgb','thermal','depth'],'range_m':3.,'bbox_uv':[10,10,30,30]},observations={'valid_observation_count':1,'rgb_thermal_observation_count':1,'valid_time_span_s':0.,'camera_baseline_m':0.,'viewpoint_spread_deg':0.},verification={'confirmed':False,'criteria':{}})
    return {'same_as_last_unique':dup,'result':{'targets':[t],'candidates':[{'thermal_support':True,'bbox_xyxy':[10,10,31,31]}],'sensor_status':{'rgb':'ok','thermal':'ok','depth':'ok'},'tracking':{'duplicate_frame':dup,'pose_status':'ok','pose_lookup':'exact'}}}
class Tests(unittest.TestCase):
    def test_duplicate_visible_not_confirmed(self):
        f=feed(True);f['result']['targets'][0]['state']='LOST_TEMPORARY';t=current_targets(f)[0];self.assertFalse(confirmed(t,f));f['same_as_last_unique']=False;self.assertFalse(current_targets(f))
    def test_stale_track_without_raw_candidate(self):
        f=feed(True);f['result']['candidates']=[];self.assertFalse(current_targets(f))
    def test_missing_depth_rejected(self):
        f=feed();f['result']['targets'][0]['image']['sensors'].remove('depth');self.assertFalse(current_targets(f))
    def test_multi_candidate_rejected(self):
        f=feed();f['result']['candidates']*=2;self.assertRaises(ValueError,current_targets,f)
    def test_multiview_only(self):
        f=feed();t=current_targets(f)[0];self.assertFalse(confirmed(t,f));t['state']='MULTI_OBSERVATION_CONFIRMED';t['verification']={'confirmed':True,'criteria':dict.fromkeys(['min_observations','min_rgb_thermal_observations','min_time_span_s','viewpoint_change'],True)};t['observations'].update(valid_observation_count=3,rgb_thermal_observation_count=3,valid_time_span_s=2.,camera_baseline_m=.6);self.assertTrue(confirmed(t,f));f['result']['tracking']['duplicate_frame']=True;self.assertFalse(confirmed(t,f))
    def test_route_crossing_rejected(self):
        self.assertFalse(route_standoff([[-3,0],[3,0]],[0,0],1.8));self.assertTrue(route_standoff([[-3,3],[3,3]],[0,0],1.8))
    def test_safe_viewpoint_candidates(self):
        g=np.zeros((100,100),dtype=np.int8);g[[0,-1],:]=100;g[:,[0,-1]]=100
        vs=viewpoints(g,.08,[-4,-4],np.eye(2),[0,0,0],[2.5,0]);self.assertTrue(vs);self.assertTrue(all(v['strict_known_route'] and v['obstacle_clearance_m']>=1.38 and v['baseline_m']>=.65 for v in vs))
    def test_unknown_no_viewpoint(self):
        self.assertFalse(viewpoints(np.full((100,100),-1),.08,[-4,-4],np.eye(2),[0,0,0],[2.5,0]))
    def test_reference_guard(self):
        r={'status':'CANDIDATE_DURING_MOTION','cancel_terminal_verified':True,'odometry_stopped_verified':True,'final_action_status':5,'final_pose':[1,2,0],'samples':[{'stamp_ns':1}]};self.assertEqual(reference(r),([1,2,0],1));r['odometry_stopped_verified']=False;self.assertRaises(RuntimeError,reference,r)
if __name__=='__main__':unittest.main()
