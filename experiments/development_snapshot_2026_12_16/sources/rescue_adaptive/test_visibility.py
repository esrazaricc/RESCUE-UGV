import unittest,numpy as np
from visibility import depth
class View(unittest.TestCase):
    def test_occlusion(self):
        cam=np.array([0.,0.,0.])
        target=np.array([0.,1.,0.])
        tri=np.array([[[-.1,1.,-.1],[.1,1.,-.1],[0.,1.,.1]]])
        def z(t): return depth(t,cam,target,100,(100,100))[50,50]
        self.assertGreater(z(tri*.5),z(tri))
        self.assertGreater(z(tri),z(tri*2))
        self.assertEqual(z(-tri),0)
