import unittest,math
import numpy as np
from mission_core import remember_terminal,Grid,candidates
from spin_policy import map_gate
from sahra_evidence import thermal_surface_evidence
from record_utils import decode
from types import SimpleNamespace
class Integration(unittest.TestCase):
    def test_terminal_memory(self):
        v=[];s=[];p=(0,0,0)
        remember_terminal(v,s,p,p)
        self.assertEqual((v,s),([],[]))
        remember_terminal(v,s,p,(.6,0,math.pi/4))
        self.assertEqual(v,[(.6,0)])
        self.assertEqual(s,[(.6,0,math.pi/4)])
    def test_prior_spin_unknown_inside_rejected(self):
        a=np.zeros((100,100),np.uint8);a[:,75]=254;a[50,56]=255
        self.assertFalse(map_gate(a,.1,[-5,-5],[0,0])['ok'])
        a[50,56]=0;a[50,60]=255
        self.assertTrue(map_gate(a,.1,[-5,-5],[0,0])['ok'])
    def test_spin_obstacle_rejected(self):
        a=np.zeros((100,100),np.uint8);a[:,60]=254
        self.assertFalse(map_gate(a,.1,[-5,-5],[0,0])['ok'])
    def test_thermal_candidate(self):
        t=np.full((240,320),29315,np.uint16);t[100:130,140:180]=30800
        d=np.full(t.shape,2.4,np.float32)
        out=thermal_surface_evidence(t,d,[dict(xyxy=[140,100,180,130],conf=.9)],(0,0,0))
        self.assertEqual(out['status'],'RGB_THERMAL_DEPTH_CANDIDATE')
        self.assertFalse(out['motion_authorized'])
        self.assertAlmostEqual(out['locations'][0]['planar_distance_m'],2.76,places=2)
        self.assertEqual(thermal_surface_evidence(t,d,[],(0,0,0))['status'],'NO_RGB_THERMAL_MATCH')
        self.assertEqual(thermal_surface_evidence(t,np.full_like(d,np.nan),[dict(xyxy=[140,100,180,130],conf=.9)],(0,0,0))['locations'][0]['status'],'INSUFFICIENT_DEPTH')
    def test_thermal_decode(self):
        a=np.array([[29315,30800]],dtype='<u2')
        msg=SimpleNamespace(encoding='mono16',is_bigendian=False,width=2,height=1,step=4,data=a.tobytes())
        np.testing.assert_array_equal(decode(msg),a)
    def test_45_degree_only_and_retry(self):
        a=np.zeros((100,100),np.uint8);a[:,75]=254;g=Grid(a,.1,[-5,-5]);s=Grid(np.zeros_like(a),.1,[-5,-5],True)
        p=(0,0,0);v=[p[:2]];seen=[p]
        c1=[c for c in candidates(p,g,s,v,seen) if c['kind']=='spin']
        self.assertEqual(len(c1),2)
        remember_terminal(v,seen,p,p)
        self.assertEqual(c1,[c for c in candidates(p,g,s,v,seen) if c['kind']=='spin'])
if __name__=='__main__':unittest.main()
