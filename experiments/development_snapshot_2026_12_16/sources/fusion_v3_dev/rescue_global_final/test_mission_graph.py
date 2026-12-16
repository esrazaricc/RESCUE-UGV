import copy,json,math,os,unittest
from pathlib import Path
import numpy as np
from mission_graph_policy import *
from mission_exploration_policy import frontier_plans
from rescue_mission_final import check_resume
from replay_final import replay
REG={'world_from_map':{'xy_m':[0.,0.],'yaw_deg':0.}}

def scene():
    # 26m long hall, observed open floor and a remote unknown frontier beyond old local radius.
    g=np.zeros((80,260),dtype=np.int16);g[:,220:]=-1
    rows=[dict(frame_local_id='A01',candidate_map_xy_m=[30.,4.],world_xy_m=[30.,4.])]
    return g,.1,[0.,0.],np.eye(2),[3.,4.,0.],rows

def movement():
    p=[3.,4.,0.];q=[5.,4.,0.];target=[30.,4.];site=[18.,4.]
    r=dict(status='PREFIX_REACHED',guide_mode=MODE,arrived_count=0,semantic_confirmed=False,error=None,final_idle_verified=True,final_stop_zone_verified=True,action_status=4,action_error_code=0,cancel_reason=None,start_pose=p,final_pose=q,start_odom_pose=p,final_odom_pose=q,start_world_xy=p[:2],final_world_xy=q[:2],target_world_xy=target,odometry_travel_m=2.,checked_path_xy=[p[:2],q[:2]],goal=dict(x=5.,y=4.,yaw=0.,strict_known_route=True,site_world_xy=site,site_kind='FRONTIER'),route_safety=dict(known_footprint_verified=True,escape_used=False,minimum_clearance_m=1.4,route_length_m=2.,terminal_regions=[dict(verified=True,radius_m=.25)]*2),final_stop_diagnostic=dict(verified=True,map_guard_verified=True,obstacle_clearance_lower_m=1.6),final_path_deviation_m=.01)
    s=dict(anchor_world_xy=target,epoch_target_world_xy=target,epoch_visited_world_xy=[q[:2],p[:2]],visited_world_xy=[q[:2],p[:2]],target_switches=0)
    return r,s

class Graph(unittest.TestCase):
    def test_remote_frontier(self):
        g,res,o,R,p,rows=scene();old,_=frontier_plans(g,res,o,R,p,rows,[]);self.assertFalse(old)
        plans,d=graph_plans(g,res,o,R,p,rows,REG,{});self.assertTrue(plans);self.assertGreater(d['positive_frontiers'],0);self.assertTrue(any(c['global_site_cost_m']>5.5 for x in plans for c in x['goals']));self.assertTrue(all(c['offline_prefix_verified'] and c['known_path_length_m']<=5.5 for x in plans for c in x['goals']))
    def test_wall_unreachable(self):
        g,res,o,R,p,rows=scene();g[:,80:90]=100;plans,d=graph_plans(g,res,o,R,p,rows,REG,{});self.assertEqual(d['positive_frontiers'],0);self.assertTrue(all(c['x']<8 for r in plans for c in r['goals']))
    def test_commitment(self):
        g,res,o,R,p,rows=scene();s={'graph_commitment':dict(site_world_xy=[17.05,4.05],target_world_xy=rows[0]['world_xy_m'],kind='FRONTIER',hops=1)};plans,d=graph_plans(g,res,o,R,p,rows,REG,s);self.assertTrue(plans);self.assertLess(dxy(plans[0]['goals'][0]['site_world_xy'],[17.05,4.05]),.4)
    def test_closed_site(self):
        g,res,o,R,p,rows=scene();s={'graph_visited_sites':[dict(world_xy=[17.05,4.05])],'graph_commitment':dict(site_world_xy=[17.05,4.05],target_world_xy=rows[0]['world_xy_m'],kind='FRONTIER',hops=1)};plans,d=graph_plans(g,res,o,R,p,rows,REG,s);self.assertTrue(all(dxy(c['site_world_xy'],[17.05,4.05])>=.55 for r in plans for c in r['goals']))
    def test_graph_budget(self):
        g,res,o,R,p,rows=scene();plans,d=graph_plans(g,res,o,R,p,rows,REG,dict(graph_motion_m=100));self.assertFalse(plans);self.assertEqual(d['reason'],'GRAPH_MOTION_BUDGET')
    def test_unsupported_start(self):
        g,res,o,R,p,rows=scene();g[40,30]=100;plans,d=graph_plans(g,res,o,R,p,rows,REG,{});self.assertFalse(plans)
    def test_transit_revisit(self):
        r,s=movement();s=graph_selected(s,r);o=graph_progress(r,s,1);self.assertEqual(o['visited_world_xy'][-1],r['final_world_xy']);self.assertEqual(len(o['graph_edges']),1);self.assertEqual(o['graph_commitment']['hops'],1)
    def test_no_idle(self):
        r,s=movement();r['final_idle_verified']=False;self.assertRaises(ValueError,graph_progress,r,graph_selected(s,r),1)
    def test_no_stop(self):
        r,s=movement();r['final_stop_diagnostic']['obstacle_clearance_lower_m']=1.29;self.assertRaises(ValueError,graph_progress,r,graph_selected(s,r),1)
    def test_aborted_action(self):
        r,s=movement();r['action_status']=6;self.assertRaises(ValueError,graph_progress,r,graph_selected(s,r),1)
    def test_no_actual_route_progress(self):
        r,s=movement();r['final_pose']=[3.,3.,0.];self.assertRaises(ValueError,graph_progress,r,graph_selected(s,r),1)
    def test_goal_reached_retired(self):
        r,s=movement();r['goal']['site_world_xy']=r['final_world_xy'];o=graph_progress(r,graph_selected(s,r),1);self.assertIsNone(o['graph_commitment']);self.assertEqual(o['graph_visited_sites'][-1]['reason'],'REACHED')
    def test_hop_budget(self):
        r,s=movement();s=graph_selected(s,r);s['graph_commitment']['hops']=MAX_HOPS;self.assertRaises(ValueError,graph_selected,s,r)
    def test_bad_graph_grid(self):
        g,res,o,R,p,rows=scene();self.assertRaises(ValueError,graph_plans,g,0.,o,R,p,rows,REG,{})
    def test_world_roundtrip(self):
        r={'world_from_map':{'xy_m':[5.,2.],'yaw_deg':23.}};self.assertLess(dxy(map_xy(world_xy([3.,4.],r),r),[3.,4.]),1e-9)
    def test_standoff_crossing(self):self.assertFalse(route_standoff([[0.,0.],[5.,0.]],[[2.,0.]]))

# A7 report shape is exercised with explicit synthetic fixture. Real live JSON is read by the runner.
class Migration(unittest.TestCase):
    def setUp(self):
        r,s=movement();p=r['final_pose'];w=r['final_world_xy'];r['guide_mode']='CONSERVATIVE_AERIAL';r['final_odom_pose']=p;last=dict(status='NO_VERIFIED_FORWARD_PREFIX',arrived_count=0,semantic_confirmed=False,error=None,final_idle_verified=True,start_world_xy=w,start_pose=p,start_odom_pose=p,final_pose=p,final_odom_pose=p);self.m=dict(architecture='persistent_runtime_A7',status=last['status'],segments=[r,last]);self.s=dict(s,visited_world_xy=[r['start_world_xy'],w],epoch_visited_world_xy=[r['start_world_xy'],w],resume_guard=dict(pose=p,odom=p,clock_ns=10));self.meta=dict(receipt_clock_ns=20,map_chassis_xyz=p[:2]+[0.])
    def test_migrate(self):
        x=migrate_a7(self.m,self.s,self.meta);self.assertEqual(x['migration'],'A7_GLOBAL_GRAPH_RESUME');self.assertEqual(x['epoch_visited_world_xy'],self.s['epoch_visited_world_xy']);g=x['resume_guard'];check_resume(g,g['pose'],g['odom'],21)
    def test_no_idle(self):self.m['segments'][-1]['final_idle_verified']=False;self.assertRaises(ValueError,migrate_a7,self.m,self.s,self.meta)
    def test_no_terminal(self):self.m['segments'][-2]['action_status']=6;self.assertRaises(ValueError,migrate_a7,self.m,self.s,self.meta)
    def test_old_clock(self):self.meta['receipt_clock_ns']=5;self.assertRaises(ValueError,migrate_a7,self.m,self.s,self.meta)
    def test_wrong_epoch(self):self.s['epoch_target_world_xy']=[9.,8.];self.assertRaises(ValueError,migrate_a7,self.m,self.s,self.meta)

@unittest.skipUnless(os.environ.get('A7_REPLAY_DIR'),'real A6 archive required')
class RealArchive(unittest.TestCase):
    def test_eight_maps(self):
        d=replay(Path(os.environ['A7_REPLAY_DIR']));self.assertEqual(len(d['results']),9);self.assertTrue(all(r['plans'] for r in d['results']));self.assertTrue(all(c['offline_prefix_verified'] for r in d['results'] for p in r['plans'] for c in p['goals']));self.assertTrue(any(c['global_site_cost_m']>5.5 for p in d['results'][-1]['plans'] for c in p['goals']))
