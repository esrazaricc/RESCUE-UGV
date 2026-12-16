import unittest
from types import SimpleNamespace as N
from bridge72 import select_marker

def marker(x=1., color=(1.,1.,1.), frame='map', typ=2, action=0):
    return N(action=action,type=typ,header=N(frame_id=frame,stamp=N(sec=1,nanosec=0)),color=N(r=color[0],g=color[1],b=color[2],a=1.),pose=N(position=N(x=x,y=2.,z=0.)),ns='test',id=1)
class Tests(unittest.TestCase):
    def test_selected(self):self.assertEqual(select_marker(N(markers=[marker(color=(0,1,0)),marker()]))['x'],1.)
    def test_ambiguous(self):self.assertIsNone(select_marker(N(markers=[marker(),marker()])))
    def test_wrong_frame(self):self.assertIsNone(select_marker(N(markers=[marker(frame='odom')])))
    def test_nonfinite(self):self.assertIsNone(select_marker(N(markers=[marker(x=float('nan'))])))
    def test_wrong_type(self):self.assertIsNone(select_marker(N(markers=[marker(typ=8)])))
    def test_deleted(self):self.assertIsNone(select_marker(N(markers=[marker(action=2)])))
