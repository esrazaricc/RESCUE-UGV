import unittest, math
from precision import configure
class Check(unittest.TestCase):
    def test_adjust(self):
        a=[.15]
        self.assertEqual(configure(lambda:a[-1],a.append)['after_m'],.08)
    def test_tighter(self):
        self.assertEqual(configure(lambda:.05,self.fail)['after_m'],.05)
    def test_reject(self):
        with self.assertRaises(RuntimeError):configure(lambda:.15,lambda x:None)
    def test_invalid(self):
        for v in (0.,float('nan'),-1.):
            with self.assertRaises(ValueError):configure(lambda:v,self.fail)
    def test_previous(self):
        g=(-10.334347229791945,-4.33456140060406)
        p=(-10.536195980875727,-4.289080515535979)
        o=(-10.462453059063813,-4.268780376185294)
        self.assertGreater(math.dist(g,p),.20)
        self.assertGreater(math.dist(g,o),.08)
        self.assertLess(math.dist(g,o),.20)
