import unittest
import numpy as np
from reach import choices,masks,idx,N
from build_map import raster
class Reach(unittest.TestCase):
    def test_open(self):
        g=np.zeros((N,N),'i1');g[[0,-1],:]=100;g[:,[0,-1]]=100
        s,k=masks(g,(0,0))
        res=choices(g,(0,0),(4,0),s,k)
        self.assertEqual(res['reachable_samples'],360)
        self.assertEqual(len(res['goals']),3)
    def test_wall(self):
        g=np.zeros((N,N),'i1');g[:,320]=100
        s,k=masks(g,(-4,0))
        self.assertFalse(s[idx(4,0)])
        self.assertEqual(choices(g,(-4,0),(4,0),s,k)['reachable_samples'],0)
    def test_triangle(self):
        g=np.zeros((N,N),'i1')
        raster(g,np.array([[[0,0,0],[3,0,0],[0,3,0]]]))
        self.assertEqual(g[idx(1,1)],100)
        self.assertEqual(g[idx(3,3)],0)
