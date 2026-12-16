import unittest,copy,json,math
from pathlib import Path
from mission_transit_policy import *
from rescue_mission_runtime_a6 import check_resume

# Replay from A5 terminal log. Unprinted fields (full odom trace, final yaw,
# receipt clock, full world history) reconstructed as fixtures, not live evidence.
def fixture():
    t=[-11.64926270027677,-9.777379784413933]; old=[-8.567272672184213,10.728456263686159]
    p=[.02296871737453765,4.163379837183899,-2.013953288100688];o=[.02051977230406073,4.130345268964624,-2.034893288100688]
    reg=[-12.821929629603611,-1.2143127379129581];a=math.radians(-.16248318032367992)
    def w(q):return [reg[0]+math.cos(a)*q[0]-math.sin(a)*q[1],reg[1]+math.sin(a)*q[0]+math.cos(a)*q[1]]
    e=[-.039437849134894676,3.6100517990031706,-1.7]
    r=dict(status='REPEATED_POSITION_STOP',history_decision='OLDER_POSITION_REVISIT',cancel_reason='LOCAL_ROUTE_REPLAN',guard=dict(causes=['TF_SHIFT'],local_shift_m=.23346256586686584,deviation_m=.06770383022035055,remaining_map_verified=True,remaining_standoff_verified=True),action_status=5,action_error_code=0,final_idle_verified=True,final_stop_zone_verified=True,arrived_count=0,semantic_confirmed=False,error=None,route_safety=dict(known_footprint_verified=True,escape_used=False,minimum_clearance_m=1.304,route_length_m=4.975,terminal_regions=[dict(verified=True,radius_m=.25)]*2),goal=dict(x=1.8386323403459488,y=-.2351657033406127,yaw=-1.118778833028674,strict_known_route=True),final_stop_diagnostic=dict(verified=True,map_guard_verified=True,obstacle_clearance_lower_m=1.6282580517204657),final_path_deviation_m=.07379111698259266,start_pose=p,start_odom_pose=o,final_pose=e,final_odom_pose=[o[0],o[1]-.5063520573858488,-1.7],start_world_xy=w(p),final_world_xy=w(e),target_world_xy=t,odometry_travel_m=.51,deferred_world_xy=[old])
    prev=copy.deepcopy(r);prev.update(status=ROTATION_REPLAN,start_pose=[.024111364950960668,4.1155186755087305,-2.8181007237532993],start_odom_pose=[.02170695337563493,4.132459713090593,-2.887900723753299],final_pose=p,final_odom_pose=o,odometry_travel_m=.003,final_world_xy=w(p))
    prev['start_world_xy']=w(prev['start_pose']);prev['guard']['local_shift_m']=.21724291577445187
    state=dict(anchor_world_xy=t,visited_world_xy=[[-12.811668992216097,-1.217247791592058],[-12.784963304093296,2.0927733978041965],[-12.809491529489492,2.4441541838648453],[-12.782340958108374,2.8931421356943154]],deferred_world_xy=[old],rotation_replans=3,resume_guard=dict(pose=p,odom=o,clock_ns=1200000000000))
    return dict(architecture='persistent_runtime_A5',status='REPEATED_POSITION_STOP',segments=[prev,r]),state,dict(receipt_clock_ns=1222000000000,map_chassis_xyz=p[:2]+[0.])
class Transit(unittest.TestCase):
    def setUp(self):self.m,self.s,self.meta=fixture();self.r=self.m['segments'][-1]
    def test_migration(self):
        o=migrate_a5(self.m,self.s,self.meta);self.assertEqual(o['visited_world_xy'],self.s['visited_world_xy']+[self.r['final_world_xy']]);self.assertEqual(o['epoch_visited_world_xy'],[self.r['start_world_xy'],self.r['final_world_xy']]);self.assertEqual(o['rotation_replans'],0);self.assertEqual(o['anchor_world_xy'],self.s['anchor_world_xy']);g=o['resume_guard'];check_resume(g,g['pose'],g['odom'],g['clock_ns']+1)
    def test_old_target_history_not_active(self):
        s=dict(self.s,epoch_target_world_xy=self.s['deferred_world_xy'][0],epoch_visited_world_xy=self.s['visited_world_xy']);self.assertEqual(epoch_history(s,self.r['target_world_xy'],self.r['start_world_xy']),[]);self.assertEqual(epoch_history(s,s['epoch_target_world_xy'],self.r['start_world_xy']),s['visited_world_xy'])
    def test_switch_bound(self):
        s=dict(self.s,epoch_target_world_xy=self.s['deferred_world_xy'][0],target_switches=MAX_SWITCHES);self.assertRaises(ValueError,selected_state,s,self.r['target_world_xy'],self.r['start_world_xy'])
    def test_same_epoch_loop(self):self.assertEqual(transit_decision(self.r,self.s['visited_world_xy']),'OLDER_POSITION_REVISIT')
    def test_new_epoch_transit(self):self.assertEqual(transit_decision(self.r,[self.r['start_world_xy']]),'NEW_POSITION')
    def test_wrong_guard(self):self.r['guard']['causes'].append('MAP_GUARD');self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_bad_stop(self):self.r['final_stop_diagnostic']['obstacle_clearance_lower_m']=1.29;self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_bad_idle(self):self.r['final_idle_verified']=False;self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_abort(self):self.r['action_status']=6;self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_wrong_clock(self):self.meta['receipt_clock_ns']=1;self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_pose_changed(self):self.s['resume_guard']=dict(self.s['resume_guard'],pose=[9.,9.,0.]);self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_no_translation(self):self.r['final_odom_pose']=self.r['start_odom_pose'];self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_no_target_gain(self):self.r['final_world_xy']=self.s['visited_world_xy'][-1];self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_missing_deferred(self):self.r['deferred_world_xy']=[];self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_failed_prior_rotation(self):self.m['segments'][0]['action_status']=6;self.assertRaises(ValueError,migrate_a5,self.m,self.s,self.meta)
    def test_target_switch_state(self):
        s=dict(self.s,epoch_target_world_xy=self.s['deferred_world_xy'][0],epoch_visited_world_xy=self.s['visited_world_xy']);o=selected_state(s,self.r['target_world_xy'],self.r['start_world_xy']);self.assertEqual(o['epoch_visited_world_xy'],[self.r['start_world_xy']]);self.assertEqual(o['target_switches'],1);self.assertEqual(o['visited_world_xy'],s['visited_world_xy'])
if __name__=='__main__':unittest.main()
