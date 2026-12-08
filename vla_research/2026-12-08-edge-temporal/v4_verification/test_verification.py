import unittest
import numpy as np
from mission_core import observation
from verification import Corroboration,thermal_support
from sahra_evidence import thermal_surface_evidence
class Verification(unittest.TestCase):
    def setUp(self):
        self.box=[dict(xyxy=[140,100,180,130],conf=.9)];self.d=np.full((240,320),2.4,np.float32);self.o=observation(self.box,self.d,(0,0,0))
        self.raw=np.full((240,320),29315,np.uint16);self.raw[100:130,140:180]=30800
    def evidence(self,t,raw=None):
        ev=thermal_surface_evidence(self.raw if raw is None else raw,self.d,self.box,(0,0,0));ev['thermal_stamp_ns']=t;return ev
    def test_three_supports(self):
        c=Corroboration()
        for i in range(1,4):
            t=i*100_000_000;s,n,ok=c.update(self.o,self.evidence(t),dict(rgb=t,depth=t));self.assertTrue(s);self.assertEqual(n,i);self.assertEqual(ok,i==3)
    def test_uniform_repeated(self):
        c=Corroboration()
        for i in range(1,5):
            t=i*100_000_000;self.assertEqual(c.update(self.o,self.evidence(t,np.full_like(self.raw,29315)),dict(rgb=t,depth=t)),(False,0,False))
    def test_stale_or_other_box(self):
        t=100_000_000;e=self.evidence(t);self.assertFalse(thermal_support(self.o,e,dict(rgb=t+21_000_000,depth=t)))
        e['locations'][0]['bbox']=[10,10,30,30];self.assertFalse(thermal_support(self.o,e,dict(rgb=t,depth=t)))
    def test_missing_depth_or_thermal(self):
        t=100_000_000;self.assertFalse(thermal_support(self.o,{},dict(rgb=t,depth=t)))
        e=self.evidence(t);e['locations'][0]['depth_spread_m']=float('nan');self.assertFalse(thermal_support(self.o,e,dict(rgb=t,depth=t)))
    def test_support_resets(self):
        c=Corroboration();t=100_000_000;c.update(self.o,self.evidence(t),dict(rgb=t,depth=t));t*=2;self.assertEqual(c.update(self.o,{},dict(rgb=t,depth=t)),(False,0,False))
