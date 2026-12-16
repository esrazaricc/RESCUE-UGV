from evidence import analyze,pixels
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from run import parse
import unittest, tempfile
class Checks(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((240,320,3),'u1')
        self.z=np.full((240,320),1.49)
        self.t=np.full((240,320),293.)
    def check(self,z=None):
        return analyze(self.rgb,self.t,self.z,None,1.64)['consistent']
    def test_cold(self):
        self.assertFalse(self.check())
    def test_mismatch(self):
        self.t[100:130,145:175]=308
        self.z[:]=4.
        self.assertFalse(self.check())
    def test_bad_depth(self):
        self.t[100:130,145:175]=308
        self.z[:]=np.nan
        self.assertFalse(self.check())
    def test_positive(self):
        self.t[100:130,145:175]=308
        self.assertTrue(self.check())
    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyze(self.rgb,self.t,self.z,Path(tmp),1.64)
            self.assertEqual(len(list(Path(tmp).glob('*.png'))),3)
    def test_thermal(self):
        m=SimpleNamespace(encoding='mono16',step=6,height=1,width=2,is_bigendian=False,data=np.array([30800,29300,0],dtype='<u2').tobytes())
        self.assertEqual(pixels(m)[0,0]*.01,308)
    def test_gazebo(self):
        self.assertEqual(parse('pose {\n name: "rescue_ugv"\n position { x: -10.4 y: -4.42 }\n}'),[-10.4,-4.42])
