import unittest,tempfile,xml.etree.ElementTree as ET
from pathlib import Path
import generate as g
class TestGenerate(unittest.TestCase):
    def test_groups(self):
        rows=[g.plan(i,42) for i in range(24)]
        self.assertEqual(len({r['id'] for r in rows}),24)
        for s,n in [('train',16),('val',4),('test',4)]:
            sub=[r for r in rows if r['split']==s];self.assertEqual(len(sub),n);self.assertEqual(set(r['mode'] for r in sub),set(g.MODES))
        self.assertEqual(g.plan(3,42),g.plan(3,42));self.assertNotEqual(g.plan(3,42),g.plan(3,43))
    def test_worlds(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'source.sdf';tree=ET.parse(Path(__file__).parent/'source_positive.sdf');mesh=root/'dummy.obj';mesh.touch()
            for u in tree.findall('.//mesh/uri'):u.text=str(mesh)
            tree.write(src)
            for i in range(4):
                spec=g.plan(i,42);dest=root/'world.sdf';g.make_scene(src,dest,spec);w=ET.parse(dest).getroot().find('world');self.assertEqual(w.get('name'),'vla_training_'+spec['id']);self.assertEqual(len(w.findall('.//sensor')),8);self.assertEqual(len(w.findall('.//sensor[@type="segmentation"]')),4);self.assertEqual(w.find("model[@name='victim_01']") is None,i==3)
                for s in w.findall('.//sensor'):self.assertTrue(s.findtext('topic').startswith('/'+w.get('name')+'/'))
                self.assertFalse(any('diff-drive' in p.get('filename','') or 'user-commands' in p.get('filename','') for p in w.findall('.//plugin')))
    def test_label(self):
        for n,r,expected in [(0,'none','none'),(10,'right','uncertain'),(20,'right','right'),(200,'left','left')]:self.assertEqual(g.label({'visible_pixels':n,'image_region':r}),(expected,None))
if __name__=='__main__':unittest.main()
