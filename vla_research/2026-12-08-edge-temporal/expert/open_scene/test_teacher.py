import unittest,tempfile,pathlib,xml.etree.ElementTree as E
import numpy as np
from teacher import *
class Tests(unittest.TestCase):
 def test_clone(self):
  with tempfile.TemporaryDirectory() as td:
   p=P(td)/'w.sdf';clone(P(__file__).with_name('reference.sdf'),p,'/private',False);r=E.parse(p);self.assertEqual(r.find('.//plugin[@name="gz::sim::systems::DiffDrive"]/topic').text,'/private/cmd_vel');self.assertEqual(r.find('.//plugin[@name="gz::sim::systems::DiffDrive"]/odom_topic').text,'/private/odom');self.assertEqual(r.find('.//model[@name="rescue_ugv"]/pose').text.split()[-1],str(YAW0))
 def test_guard(self):
  s={'ranges':np.full(360,np.inf),'angle_min':-math.pi,'angle_increment':2*math.pi/359,'range_min':.12,'range_max':12,'world_pose':[0,0,0,.4]};self.assertTrue(guard(s,(3,0),True));s['ranges'][180]=.4;self.assertFalse(guard(s,(3,0),False));s['ranges'][180]=np.nan;self.assertFalse(guard(s,(3,0),False));s['ranges'][180]=np.inf;s['world_pose'][0]=1.8;self.assertFalse(guard(s,(3,0)))
 def test_sync(self):
  b={k:[(1000000000,9,None)] for k in KEYS};b['odom']=[(1000000000,9,[0,0,0,0,0])];self.assertIsNotNone(pick(b,0,10));self.assertIsNone(pick(b,1000000000,10));self.assertIsNone(pick(b,0,15));b['depth']=[(1000000001,9,None)];self.assertIsNone(pick(b,0,10))
 def test_relative(self):
  np.testing.assert_allclose(relative([1,1,math.pi/2,0,0],[1,0,math.pi/2,0,0]),[1,0,0,0,0],atol=1e-8)
 def test_truth_model(self):
  from types import SimpleNamespace as N
  q=N(w=math.cos(YAW0/2),x=0,y=0,z=math.sin(YAW0/2))
  p=N(name='rescue_ugv',position=N(x=0,y=0,z=.21),orientation=q)
  w=truth_data(N(pose=[p]))
  self.assertAlmostEqual(w[2],YAW0)
  scan={'lidar_reported_pose':[0,0,0,.41]}
  self.assertEqual(with_truth(scan,w)['world_pose'],w)
  self.assertNotIn('world_pose',scan)
  with self.assertRaises(ValueError):truth_data(N(pose=[]))
  with self.assertRaises(ValueError):truth_data(N(pose=[p,p]))
 def test_truth_sync(self):
  b={k:[(1000000000,9,None)] for k in KEYS}
  b['odom']=[(1000000000,9,[0,0,0,0,0])]
  b['truth']=[(1300000000,9,[0,0,YAW0,.21])]
  self.assertIsNone(pick(b,0,10))
  b['truth']=[(1000000000,9,[0,0,YAW0,.21])]
  self.assertIsNotNone(pick(b,0,10))
 def test_pose_plugin(self):
  with tempfile.TemporaryDirectory() as td:
   p=P(td)/'w.sdf';clone(P(__file__).with_name('reference.sdf'),p,'/private',False)
   pp=E.parse(p).find('.//plugin[@name="gz::sim::systems::PosePublisher"]')
   self.assertEqual(pp.findtext('publish_model_pose'),'true')
   self.assertEqual(pp.findtext('publish_link_pose'),'false')
   self.assertEqual(pp.findtext('use_pose_vector_msg'),'true')
if __name__=='__main__':unittest.main()
