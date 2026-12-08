import unittest,time
import numpy as np
from fusion import pack,unpack,sync,evidence,SHAPES,DTYPES
from multi_client import pick,decode
from types import SimpleNamespace as S
class Tests(unittest.TestCase):
 def test_roundtrip(self):
  rng=np.random.default_rng(4)
  for k in SHAPES:
   a=rng.integers(0,250,SHAPES[k]).astype(DTYPES[k]); b=unpack(k,pack(k,a));np.testing.assert_array_equal(a,b)
 def test_payload_invalid(self):
  a=np.zeros(SHAPES['depth'],np.float32);p=pack('depth',a);p['sha256']='0'*64
  with self.assertRaises(ValueError):unpack('depth',p)
 def test_stamps(self):
  self.assertEqual(sync({'rgb':100000000,'depth':100000000,'thermal':110000000}),10)
  with self.assertRaises(ValueError):sync({'rgb':100000000,'depth':120000001,'thermal':100000000})
 def test_pick(self):
  a={'rgb':[(100000000,9,None),(200000000,9,None)],'depth':[(100000000,9,None)],'thermal':[(100000000,9,None)]};last={k:0 for k in a}
  self.assertEqual(pick(a,last,10)['rgb'][0],100000000);self.assertIsNone(pick(a,last,12));self.assertIsNone(pick(a,{k:100000000 for k in a},10))
 def test_depth_layout(self):
  a=np.full((240,320),2.5,dtype='<f4');m=S(width=320,height=240,step=1280,data=a.tobytes(),pixel_format_type=1,DESCRIPTOR=S(fields_by_name={'pixel_format_type':S(enum_type=S(values_by_number={1:S(name='R_FLOAT32')}))}));np.testing.assert_array_equal(decode('depth',m),a)
 def test_thermal_layout(self):
  a=np.full((240,320),30800,dtype='<u2');m=S(width=320,height=240,step=640,data=a.tobytes(),pixel_format_type=1,DESCRIPTOR=S(fields_by_name={'pixel_format_type':S(enum_type=S(values_by_number={1:S(name='L_INT16')}))}));np.testing.assert_array_equal(decode('thermal',m),a)
 def test_candidate(self):
  t=np.full((240,320),29315,np.uint16);d=np.full((240,320),2.5,np.float32);t[110:130,60:140]=30800;b=[{'xyxy':[50,100,150,140],'confidence':.8}];r=evidence(d,t,b);self.assertEqual(r['status'],'RGB_THERMAL_DEPTH_CANDIDATE');self.assertEqual(r['candidates'][0]['depth_median_m'],2.5);self.assertFalse(r['motion_authorized'])
  self.assertEqual(evidence(d,t,[])['status'],'NO_RGB_CANDIDATE');self.assertEqual(evidence(d,np.full_like(t,29315),b)['status'],'NO_RGB_THERMAL_DEPTH_SUPPORT');d[:]=np.inf;self.assertEqual(evidence(d,t,b)['status'],'NO_RGB_THERMAL_DEPTH_SUPPORT')
 def test_depth_spread(self):
  t=np.full((240,320),29315,np.uint16);d=np.ones((240,320),np.float32);t[100:140,50:150]=30800;d[120:140,50:150]=3;b=[{'xyxy':[50,100,150,140],'confidence':.8}];r=evidence(d,t,b);self.assertEqual(r['candidates'][0]['status'],'DEPTH_SPREAD_REJECT')
if __name__=='__main__':unittest.main()
