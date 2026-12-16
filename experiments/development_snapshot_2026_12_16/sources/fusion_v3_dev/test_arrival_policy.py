import unittest
import numpy as np
import rescue_arrival_policy as a

class TestArrival(unittest.TestCase):
    def test_far_confirmation_is_not_arrival(self):
        self.assertFalse(a.near({'image':{'range_m':8.4}},[0,0,0],[8.4,0]))
    def test_near_requires_both(self):
        self.assertTrue(a.near({'image':{'range_m':1.6}},[0,0,0],[1.9,0]))
        self.assertFalse(a.near({'image':{'range_m':2.1}},[0,0,0],[1.9,0]))
        self.assertFalse(a.near({'image':{'range_m':1.6}},[0,0,0],[2.1,0]))
        self.assertFalse(a.near({'image':{'range_m':1.0}},[0,0,0],[1.2,0]))
    def test_standoff(self):
        self.assertEqual(a.minimum(8),6)
        self.assertEqual(a.minimum(4.1),3.5)
        self.assertEqual(a.minimum(2.2),1.8)
    def test_known_goal(self):
        g=np.zeros((100,120),int);d={};pose=[3,5,0];target=[8,5]
        goals=a.plan(g,.1,[0,0],np.eye(2),pose,target,[pose],d)
        self.assertTrue(d['known_arrival_exists']);self.assertTrue(goals)
        self.assertEqual(d['mode'],'KNOWN_ROUTE_TO_ARRIVAL')
        self.assertTrue(all(x['strict_known_route'] and x['max_route_length_m']==2.5 for x in goals))
        self.assertGreater(goals[0]['range_gain_m'],0)
    def test_unknown_not_traversable(self):
        g=np.full((100,120),-1,int);g[:,:50]=0;d={};pose=[2.5,5,0]
        goals=a.plan(g,.1,[0,0],np.eye(2),pose,[9,5],[pose],d)
        self.assertFalse(d['known_arrival_exists'])
        self.assertTrue(all(x['x']<5 for x in goals))
    def test_blocked_start(self):
        g=np.zeros((100,120),int);g[49:53,29:33]=100;d={}
        self.assertEqual(a.plan(g,.1,[0,0],np.eye(2),[3,5,0],[8,5],[],d),[])
        self.assertEqual(d['reason'],'START_NOT_SAFE')
    def test_invalid_resume(self):
        with self.assertRaises(ValueError):a.resume_confirmed({'status':'SENSOR_MULTI_VIEW_CONFIRMED','sensor_confirmed_count':1},{},[])
if __name__=='__main__':unittest.main(verbosity=2)
