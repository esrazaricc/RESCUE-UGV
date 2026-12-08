import tempfile,unittest,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import collect as c
import generate_complex as g

class TestComplex(unittest.TestCase):
 def setUp(self):
  self.source=Path(__file__).with_name('source_world_reference.sdf');_,_,_,self.poses=g.inspect(self.source,False)
 def test_split(self):
  specs=[g.plan(i,self.poses,20261209) for i in range(24)]
  self.assertEqual([sum(s['split']==k for s in specs) for k in ('train','val','test')],[12,4,8]);self.assertTrue(all(s['region']=='victim_03' for s in specs if s['split']=='test'));self.assertEqual(len({tuple(s['views']['view0'][:2]) for s in specs}),24)
 def test_world(self):
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'world.sdf';g.make_world(self.source,out,g.plan(0,self.poses,1),False);w=ET.parse(out).getroot().find('world')
   self.assertEqual(len(w.findall('model')),69);self.assertIsNone(w.find("model[@name='rescue_ugv']"));self.assertIsNone(w.find("model[@name='aerial_recon']"));self.assertEqual(len(w.findall('.//sensor')),12)
   self.assertEqual(len(w.findall('.//plugin/label[.="10"]')),3)
   self.assertTrue(all(Path(u.text).is_absolute() for u in w.findall('.//mesh/uri')))
   self.assertEqual(len(w.findall('.//sensor[@type="depth_camera"]')),4)
 def test_depth(self):
  a=np.full((240,320),3.25,dtype='<f4');msg=SimpleNamespace(DESCRIPTOR=SimpleNamespace(fields_by_name={'pixel_format_type':SimpleNamespace(enum_type=SimpleNamespace(values_by_number={1:SimpleNamespace(name='R_FLOAT32')}))}),pixel_format_type=1,width=320,height=240,step=1280,data=a.tobytes(),header=SimpleNamespace(stamp=SimpleNamespace(sec=1,nsec=2)))
  stamp,result,fmt=c.decode(msg,'depth');self.assertEqual(stamp,1000000002);np.testing.assert_array_equal(a,result);msg.step=1279;self.assertRaises(ValueError,c.decode,msg,'depth')
 def test_save(self):
  with tempfile.TemporaryDirectory() as d:
   c.VIEWS={'view0':(0,0,.33,0)};rgb=np.zeros((240,320,3),np.uint8);seg=rgb.copy();seg[20:30,100:110,2]=10;depth=np.full((240,320),2.5,np.float32);depth[20,100]=np.inf
   info=c.save_pair(Path(d),'view0',rgb,seg,depth,500000000,['RGB_INT8','RGB_INT8','R_FLOAT32']);self.assertEqual(info['visible_pixels'],100);self.assertEqual(info['victim_depth_valid_pixels'],99);self.assertEqual(info['victim_depth_median_m'],2.5)
 def test_asset_guard(self):
  self.assertRaises(FileNotFoundError,g.inspect,self.source)
if __name__=='__main__':unittest.main()
