import unittest,copy
import numpy as np
from scipy.sparse.csgraph import dijkstra
import rescue_mission_plan as p
from rescue_mission_integrated import choose_live

def evidence(ids=('Q1','Q2')):
    return dict(status='AERIAL_EVIDENCE_JOIN_COMPLETE',registration_validated=False,localization_validated=False,motion_authorized=False,candidates=[dict(frame_local_id=i,status='RGB_THERMAL_DEPTH_SUPPORTED',rgb_support=True,thermal_support=True,depth_valid=True,registration_validated=False,localization_validated=False,motion_authorized=False,thermal_bbox_iou=.8,confidence=.9,world_xy_m=[x*3.,0.],candidate_map_xy_m=[x*3.,0.]) for x,i in enumerate(ids)])
class Tests(unittest.TestCase):
    def test_no_diagonal_corner_cut(self):
        m=np.array([[True,False],[False,True]]);self.assertTrue(np.isinf(dijkstra(p.graph(m,np.ones((2,2)),1),indices=0)[3]))
    def test_unknown_cost(self):
        m=np.ones((1,3),bool);self.assertEqual(dijkstra(p.graph(m,np.array([[1.,4.,1.]]),1),indices=0)[2],5)
    def test_id_independent_tracking(self):
        tracks=[];choose_live(evidence(),tracks);e=evidence(('NEW1','NEW2'));e['candidates'].reverse();choose_live(e,tracks);self.assertEqual(len(tracks),2);self.assertEqual(tracks[0]['last_frame_id'],'NEW1');self.assertEqual(tracks[0]['observations'],2)
    def test_ambiguous_rejected(self):
        tracks=[];e=evidence();e['candidates'][1]['world_xy_m']=[.1,0.];self.assertRaises(RuntimeError,choose_live,e,tracks)
    def test_unsupported_rejected(self):
        e=evidence();e['candidates'][0]['rgb_support']=False;self.assertEqual(len(p.supported(e)),1)
    def test_invalid_flags(self):
        e=evidence();e['motion_authorized']=True;self.assertRaises(RuntimeError,p.supported,e)
if __name__=='__main__':unittest.main()
