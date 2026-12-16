import unittest,tempfile,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from calibrate import compare,make_world,KINDS
class Tests(unittest.TestCase):
 def fixture(self):
  rgb=np.zeros((240,320,3),np.uint8);depth=np.full((240,320),np.inf,np.float32);thermal=np.full((240,320),29315,np.uint16)
  for y,x in [(30,30),(40,180),(90,100),(160,50),(170,250)]:
   rgb[y:y+16,x:x+20,0]=255;depth[y:y+16,x:x+20]=3;thermal[y:y+16,x:x+20]=30800
  return rgb,depth,thermal
 def test_alignment(self):self.assertTrue(compare(*self.fixture())[0]['alignment_screen_pass'])
 def test_shift(self):
  a,b,c=self.fixture();self.assertFalse(compare(a,np.roll(b,5,axis=1),c)[0]['alignment_screen_pass'])
 def test_missing(self):
  a,b,c=self.fixture();c[:]=29315;self.assertFalse(compare(a,b,c)[0]['alignment_screen_pass'])
 def test_world(self):
  s=Path(__file__).with_name('source_reference.sdf');before=s.read_bytes()
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'world.sdf';make_world(s,out);w=ET.parse(out).getroot().find('world');self.assertEqual(len(w.findall('model')),6);self.assertEqual(len(w.findall('.//sensor')),3);self.assertFalse(w.findall('.//joint'));self.assertNotIn(b'cmd_vel',out.read_bytes());self.assertEqual(s.read_bytes(),before)
   original=ET.parse(s).getroot().find("world/model[@name='rescue_ugv']")
   for k,n in KINDS.items():
    a=original.find(f'.//sensor[@name="{n}"]');b=w.find(f'.//sensor[@name="{n}"]');self.assertEqual(ET.canonicalize(ET.tostring(a.find('camera')),strip_text=True),ET.canonicalize(ET.tostring(b.find('camera')),strip_text=True));self.assertEqual(a.findtext('pose'),b.findtext('pose'))
if __name__=='__main__':unittest.main()
