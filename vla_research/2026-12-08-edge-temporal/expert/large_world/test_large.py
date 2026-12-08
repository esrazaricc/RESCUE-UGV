import unittest,tempfile,pathlib,xml.etree.ElementTree as E
import numpy as np
import teacher as t, route as r
class Tests(unittest.TestCase):
 def test_clone_preserves_all_poses(self):
  with tempfile.TemporaryDirectory() as td:
   src=pathlib.Path(__file__).with_name('large_reference.sdf');dst=pathlib.Path(td)/'w.sdf';m=t.clone(src,dst,'/private',False)
   a=E.parse(src);b=E.parse(dst)
   self.assertEqual([(x.get('name'),x.findtext('pose')) for x in a.findall('.//world/model')],[(x.get('name'),x.findtext('pose')) for x in b.findall('.//world/model')]);self.assertEqual(m['start_world_pose'],[-12.77,-1.19,0.,.21]);self.assertEqual(b.find('.//plugin[@name="gz::sim::systems::DiffDrive"]/topic').text,'/private/cmd_vel')
   self.assertEqual(len(a.findall('.//collision')),len(b.findall('.//collision')))
 def test_missing_assets(self):
  with tempfile.TemporaryDirectory() as td:
   with self.assertRaises((ValueError,FileNotFoundError)):t.clone(pathlib.Path(__file__).with_name('large_reference.sdf'),pathlib.Path(td)/'w.sdf','/private',True)
 def test_grid_route(self):
  g=np.full((r.N,r.N),3.);g[:,140:155]=0;g[130:172,140:155]=3
  name,pts,d=r.plan(g,[-7,0],{'v':[7,0]});self.assertEqual(name,'v');self.assertTrue(all(r.line_clear(g,a,b) for a,b in zip(pts,pts[1:])));self.assertGreater(d,10)
 def test_no_route(self):
  g=np.full((r.N,r.N),3.);g[:,140:155]=0
  with self.assertRaises(ValueError):r.plan(g,[-7,0],{'v':[7,0]})
 def test_guard(self):
  g=np.full((r.N,r.N),3.);s={'ranges':np.full(360,np.inf),'angle_min':-t.math.pi,'angle_increment':2*t.math.pi/359,'range_min':.12,'range_max':12,'world_pose':[0,0,0,.21]};self.assertTrue(t.guard(s,g,{'v':[3,0]},True));s['ranges'][180]=1.1;self.assertFalse(t.guard(s,g,{'v':[3,0]},False));s['ranges'][180]=np.inf;self.assertFalse(t.guard(s,g,{'v':[1,0]},False));g[:]=0;self.assertFalse(t.guard(s,g,{'v':[3,0]},True))
 def test_stamp(self):
  b={k:[(1000000000,9,None)] for k in t.KEYS};b['odom']=[(1000000000,9,[0,0,0,0,0])];self.assertIsNotNone(t.pick(b,0,10));self.assertIsNone(t.pick(b,1000000000,10));b['depth']=[(1000000001,9,None)];self.assertIsNone(t.pick(b,0,10))
 def test_pose_transform(self):
  a=E.fromstring('<model><pose>2 3 4 0 0 1.5707963267948966</pose></model>');np.testing.assert_allclose(r.transform(np.array([[1,0,0]]),r.pose(a)),[[2,4,4]],atol=1e-8)
 def test_mesh_parse(self):
  with tempfile.TemporaryDirectory() as td:
   f=pathlib.Path(td)/'a.obj';f.write_text('v 0 0 0\nv 1 0 0\nv 0 1 1\nf 1 2 3\n');v,faces=r.obj(f);self.assertEqual(v.shape,(3,3));self.assertEqual(faces,[[0,1,2]])
 def test_raster(self):
  with tempfile.TemporaryDirectory() as td:
   f=pathlib.Path(td)/'a.sdf';f.write_text('''<sdf><world name="rescue_disaster_30x30_v4"><model name="rescue_ugv"><pose>-4 0 .21 0 0 0</pose></model><model name="victim_01"><pose>4 0 0 0 0 0</pose></model><model name="victim_02"><pose>4 5 0 0 0 0</pose></model><model name="victim_03"><pose>4 -5 0 0 0 0</pose></model><model name="low"><pose>0 0 .1 0 0 0</pose><link><collision><geometry><box><size>1 1 .2</size></box></geometry></collision></link></model><model name="high"><pose>-3 4 3 0 0 0</pose><link><collision><geometry><box><size>1 1 .2</size></box></geometry></collision></link></model></world></sdf>''');g,m=r.raster(f);self.assertEqual(r.clear_at(g,[0,0]),0);self.assertGreater(r.clear_at(g,[-3,4]),1.15);self.assertEqual(r.clear_at(g,[4,0]),0)
if __name__=='__main__':unittest.main()
