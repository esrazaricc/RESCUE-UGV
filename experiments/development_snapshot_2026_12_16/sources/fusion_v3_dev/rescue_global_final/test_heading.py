import unittest,numpy as np
from scipy.ndimage import binary_erosion
from rescue_heading_audit import kernel,lattice
from rescue_heading_prefix import prefix
class HeadingTests(unittest.TestCase):
    def test_orientation(self):
        free=np.zeros((31,41),bool);free[12:19,:]=True
        self.assertTrue(binary_erosion(free,kernel(.5,.2,0,.1))[15,20])
        self.assertFalse(binary_erosion(free,kernel(.5,.2,2,.1))[15,20])
    def test_sweep_forward(self):
        free=np.ones((31,31),bool);free[15,19]=False
        self.assertTrue(binary_erosion(free,kernel(.2,.2,0,.1))[15,15])
        self.assertFalse(binary_erosion(free,kernel(.2,.2,0,.1,.2))[15,15])
    def test_wall(self):
        free=np.ones((31,41),bool);free[:,20]=False
        d,_,_=lattice(free,.2,.2,.1,(15,10),0)
        self.assertFalse(np.isfinite(d[:,:,21:]).any())
    def test_unknown_prefix(self):
        g=np.zeros((60,100),int);g[:,50:]=-1
        guide=np.c_[np.linspace(2,9,71),np.full(71,3.)]
        goals=prefix(g,.1,[0,0],np.eye(2),[2,3],guide,[[9,3]])
        self.assertTrue(goals)
        self.assertTrue(all(x['x']<4.2 and x['strict_known_route'] for x in goals))
    def test_no_prefix(self):
        g=np.full((60,100),-1,int)
        self.assertEqual(prefix(g,.1,[0,0],np.eye(2),[2,3],[[2,3],[9,3]],[[9,3]]),[])
if __name__=='__main__':unittest.main()
