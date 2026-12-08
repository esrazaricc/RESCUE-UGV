import unittest
from types import SimpleNamespace as S
import numpy as np
from recorder import match,relative,decode,wrap
class Tests(unittest.TestCase):
 def test_match(self):
  b={k:[(1_000_000_000,None)] for k in ('rgb','depth','lidar','odom')};self.assertIsNotNone(match(b,1_100_000_000,0));self.assertIsNone(match(b,2_000_000_000,0));self.assertIsNone(match(b,1_100_000_000,1_000_000_000));b['depth']=[(1_001_000_000,None)];self.assertIsNone(match(b,1_100_000_000,0))
 def test_skew(self):
  b={k:[(1_000_000_000,None)] for k in ('rgb','depth','lidar','odom')};b['lidar']=[(850_000_000,None)];self.assertIsNone(match(b,1_100_000_000,0))
 def test_relative(self):
  np.testing.assert_allclose(relative([0,1,np.pi/2,.1,-.2],[0,0,np.pi/2,0,0]),[1,0,0,.1,-.2],atol=1e-7)
 def test_decode(self):
  m=S(encoding='bgr8',width=1,height=1,step=4,is_bigendian=False,data=bytes([3,2,1,0]));np.testing.assert_array_equal(decode(m),[[[1,2,3]]]);m=S(encoding='32FC1',width=1,height=1,step=4,is_bigendian=True,data=np.array([2.5],dtype='>f4').tobytes());self.assertEqual(decode(m)[0,0],2.5)
if __name__=='__main__':unittest.main()
