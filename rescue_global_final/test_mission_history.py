import math, unittest, copy
from mission_history_policy import history_decision, migrate_repeat
from rescue_mission_runtime_a3 import world,check_resume
from rescue_heading_prefix_a3 import prefix
import numpy as np

# Reconstructed regression, not the original full report: measured map XY, net odometry,
# stop clearance and target range from A2 live log. Yaw and odometry endpoint fixture
# are synthetic where log omits full pose; actual migration reads original JSON on WSL.
def fixture():
    reg={'world_from_map':{'xy_m':[-12.828109263500151,-1.213231234720504],'yaw_deg':-.1465537726426569}}
    p=[.01285576151557967,3.3101039556826857,1.7096971476317568]; q=[.009262655142346088,3.6574210754738288,1.74]
    op=[.05313598098395602,3.274312633609514,1.671307147631757];oq=[op[0],op[1]+.39760536060424745,1.74]
    a=[-8.567272672184213,10.728456263686159];h=[[-12.811668992216097,-1.217247791592058],world(p,reg)]
    prev={'status':'PREFIX_REACHED','final_idle_verified':True,'final_stop_zone_verified':True,'final_world_xy':h[-1],'final_pose':p,'final_odom_pose':op}
    r={'status':'REPEATED_POSITION_STOP','arrived_count':0,'semantic_confirmed':False,'error':None,'action_status':4,'action_error_code':0,'final_idle_verified':True,'final_stop_zone_verified':True,'start_pose':p,'final_pose':q,'start_odom_pose':op,'final_odom_pose':oq,'start_world_xy':world(p,reg),'final_world_xy':world(q,reg),'target_world_xy':a,'odometry_travel_m':.41,'goal':{'x':.0061837947590710485,'y':3.844834205464281,'yaw':1.7405045922648201,'strict_known_route':True},'route_safety':{'minimum_clearance_m':1.405,'route_length_m':.573,'known_footprint_verified':True,'escape_used':False,'terminal_regions':[{'verified':True,'radius_m':.25}]*2},'final_path_deviation_m':.03692113872265529,'final_stop_diagnostic':{'verified':True,'map_guard_verified':True,'obstacle_clearance_lower_m':1.713622332659739}}
    return {'status':'REPEATED_POSITION_STOP','segments':[prev,r]},{'anchor_world_xy':a,'visited_world_xy':h},r
class HistoryTests(unittest.TestCase):
    def test_short_forward(self):
        m,s,r=fixture();self.assertEqual(history_decision(r,s['visited_world_xy']),'SHORT_FORWARD_PROGRESS')
    def test_older_revisit(self):
        m,s,r=fixture();h=s['visited_world_xy'];h.insert(0,r['final_world_xy']);self.assertEqual(history_decision(r,h),'OLDER_POSITION_REVISIT')
    def test_short_backwards(self):
        m,s,r=fixture();r['target_world_xy']=[r['start_world_xy'][0],r['start_world_xy'][1]-10];self.assertEqual(history_decision(r,s['visited_world_xy']),'SHORT_MOVE_WITHOUT_TARGET_GAIN')
    def test_no_motion(self):
        m,s,r=fixture();r['final_odom_pose']=r['start_odom_pose'];self.assertEqual(history_decision(r,s['visited_world_xy']),'UNVERIFIED_PROGRESS')
    def test_failed_nav(self):
        m,s,r=fixture();r['action_status']=6;r['action_error_code']=105;self.assertEqual(history_decision(r,s['visited_world_xy']),'UNVERIFIED_PROGRESS')
    def test_migrate(self):
        m,s,r=fixture();v=migrate_repeat(m,s,114800000000);self.assertEqual(v['visited_world_xy'],s['visited_world_xy']+[r['final_world_xy']]);check_resume(v['resume_guard'],r['final_pose'],r['final_odom_pose'],200000000000)
    def test_unsafe_reject(self):
        m,s,r=fixture();r['final_stop_zone_verified']=False;self.assertRaises(ValueError,migrate_repeat,m,s,114800000000)
    def test_missing_region_reject(self):
        m,s,r=fixture();r['route_safety']['terminal_regions']=[];self.assertRaises(ValueError,migrate_repeat,m,s,114800000000)
    def test_reset_reject(self):
        m,s,r=fixture();v=migrate_repeat(m,s,114800000000);self.assertRaises(RuntimeError,check_resume,v['resume_guard'],r['final_pose'],r['final_odom_pose'],1)
    def test_filter_before_ranking(self):
        g=np.zeros((100,100),int);guide=np.c_[np.linspace(2,8,61),np.full(61,5.)];goals=prefix(g,.1,[0,0],np.eye(2),[2,5],guide,[[9,5]],lambda q:q[0]<4);self.assertTrue(goals);self.assertTrue(all(x['x']<4 for x in goals))
if __name__=='__main__':unittest.main()
