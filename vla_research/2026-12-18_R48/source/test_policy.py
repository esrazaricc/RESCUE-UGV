import copy,unittest
from policy import select,next_visit
class Test(unittest.TestCase):
    def setUp(self):
        self.m={'raw_action':'VERIFY','aerial_ns':100_000_000_000,'selected_target':{'target_id':'X','map_xy_provisional':[1.,2.]}}
        self.v=[{'target_id':'X','eligible_for_visit':True,'map_xy':[1.,2.],'position_sigma_m':.6}]
    def test_select(self):self.assertEqual(select(self.m,self.v,101_000_000_000),'X')
    def test_stop(self):self.m['raw_action']='STOP';self.assertIsNone(select(self.m,self.v,101_000_000_000))
    def test_unconfirmed(self):self.v[0]['eligible_for_visit']=False;self.assertIsNone(select(self.m,self.v,101_000_000_000))
    def test_stale(self):self.assertIsNone(select(self.m,self.v,131_000_000_000))
    def test_reported(self):self.assertIsNone(select(self.m,self.v,101_000_000_000,['X']))
    def test_uncertainty(self):self.v[0]['position_sigma_m']=1.1;self.assertIsNone(select(self.m,self.v,101_000_000_000))
    def test_shift(self):self.v[0]['map_xy']=[2.,2.];self.assertIsNone(select(self.m,self.v,101_000_000_000))
    def test_report(self):self.assertEqual(next_visit('X',{'visit_verified':True},1),'REPORT')
    def test_retry(self):self.assertEqual(next_visit('X',{'visit_verified':False},1),'APPROACH')
    def test_hold(self):self.assertEqual(next_visit('X',{'visit_verified':False},3),'HOLD')
    def test_contradiction(self):self.assertEqual(next_visit('X',{'visit_verified':True,'visit_contradicted_by':'AMBIGUOUS'},1),'HOLD')
if __name__=='__main__':unittest.main()
