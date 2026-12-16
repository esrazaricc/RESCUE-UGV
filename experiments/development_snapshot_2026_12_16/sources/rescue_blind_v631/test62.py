import unittest
from search63 import stable,retry_ok
class Short(unittest.TestCase):
    def setUp(self):
        self.w=[(i*200000000,dict(translation=[0,0,0],quat=[0,0,0,1]),[1.,2.,0]) for i in range(8)]
        self.r=dict(status='STOPPED_ALTERNATIVE_PLANNED',interruption='STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD',failed_guards=['tf'],action_status=5,action_error_code=0,final_idle_verified=True,terminal_stop={'verified':True},motion_authorized=False,restart_required=True)
    def test_stable(self):self.assertTrue(stable(self.w))
    def test_short(self):self.assertFalse(stable(self.w[1:]))
    def test_jump(self):
        self.w[-1][1]['translation'][0]=.06
        self.assertFalse(stable(self.w))
    def test_rotation(self):
        self.w[-1][2][2]=.1
        self.assertFalse(stable(self.w))
    def test_retry(self):self.assertTrue(retry_ok(self.r,0,1))
    def test_disabled(self):self.assertFalse(retry_ok(self.r,0,0))
    def test_limit(self):self.assertFalse(retry_ok(self.r,1,1))
    def test_unsafe(self):
        for k,v in [('failed_guards',['tf','grid']),('final_idle_verified',False),('terminal_stop',{}),('restart_required',False),('action_status',6),('motion_authorized',True)]:
            self.assertFalse(retry_ok(self.r|{k:v},0,1))
