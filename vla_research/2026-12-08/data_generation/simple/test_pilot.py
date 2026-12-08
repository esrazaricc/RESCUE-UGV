import unittest,tempfile,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
import collect as c
class PilotTest(unittest.TestCase):
    def test_world(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'world.sdf';src.write_bytes((Path(__file__).parent/'source_positive.sdf').read_bytes())
            # Use a temporary path for mesh resolution, never render this placeholder.
            tree=ET.parse(src);mesh=root/'dummy.obj';mesh.touch()
            for u in tree.findall('.//mesh/uri'):u.text=str(mesh)
            tree.write(src)
            for blocked in (False,True):
                dst=root/f'{blocked}.sdf';c.make_world(src,dst,blocked);w=ET.parse(dst).getroot().find('world')
                self.assertIsNone(w.find("model[@name='rescue_ugv']"));self.assertEqual(len(w.findall('.//sensor')),8)
                self.assertEqual(len(w.findall('.//sensor[@type="segmentation"]')),4)
                self.assertEqual(w.findtext("model[@name='victim_01']//visual/plugin/label"),'10')
                self.assertEqual(w.find("model[@name='training_occluder']") is not None,blocked)
                self.assertFalse(any('diff-drive' in p.get('filename','') or 'user-commands' in p.get('filename','') for p in w.findall('.//plugin')))
    def test_mask(self):
        a=np.zeros((240,320,3),np.uint8);a[:,:,2]=2;a[20:30,40:60,2]=10
        info,mask=c.annotate(a);self.assertEqual(info['visible_pixels'],200);self.assertEqual(info['image_region'],'left');self.assertEqual(info['bbox_xyxy_exclusive'],[40,20,60,30]);self.assertEqual(mask.sum(),200)
    def test_empty(self):
        info,_=c.annotate(np.zeros((240,320,3),np.uint8));self.assertFalse(info['visible']);self.assertIsNone(info['bbox_xyxy_exclusive'])
    def test_decode(self):
        a=np.zeros((240,964),np.uint8);a[:,2:960:3]=10
        enum=N(values_by_number={1:N(name='RGB_INT8')});msg=N(DESCRIPTOR=N(fields_by_name={'pixel_format_type':N(enum_type=enum)}),pixel_format_type=1,width=320,height=240,step=964,data=a.tobytes(),header=N(stamp=N(sec=1,nsec=2)))
        stamp,img,fmt=c.decode(msg,'seg');self.assertEqual(stamp,1000000002);self.assertEqual(img.shape,(240,320,3));self.assertTrue((img[:,:,2]==10).all());msg.step=1
        with self.assertRaises(ValueError):c.decode(msg,'seg')
if __name__=='__main__':unittest.main()
