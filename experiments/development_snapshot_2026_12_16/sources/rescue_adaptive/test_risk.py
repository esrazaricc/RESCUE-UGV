import unittest,math
from risk import screening
import numpy as np
class Risk(unittest.TestCase):
    def setUp(self):
        self.grid=np.zeros((640,640),'i1')
        self.c=dict(via=[[0,0,0]],goal=[6,0,0],target=[8,0])
    def test_split(self):
        a=screening(self.grid,[-6,0],self.c)
        self.assertEqual(len(self.c['via']),3)
        self.assertTrue(all(s['max_leg_m']<=5 for s in a['sections']))
    def test_avoid_unknown(self):
        self.grid[:,340:360]=-1
        with self.assertRaises(ValueError):screening(self.grid,[-6,0],self.c)
    def test_block(self):
        self.grid[:,340:360]=100
        with self.assertRaises(ValueError):screening(self.grid,[-6,0],self.c)
    def test_unmodified(self):
        self.c['goal']=[4,0,0]
        screening(self.grid,[-3,0],self.c)
        self.assertEqual(len(self.c['via']),1)
    def test_reject_too_long(self):
        self.c['goal']=[11,0,0]
        with self.assertRaises(ValueError):screening(self.grid,[-3,0],self.c)
