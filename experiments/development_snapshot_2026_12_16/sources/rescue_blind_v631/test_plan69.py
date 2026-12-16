import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch, Mock
import plan69

class Tests(unittest.TestCase):
    def test_lock_read(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertFalse(plan69.stop_evidence(p)['present'])
            f=p/'stop_interlock.json';f.write_text('{"task_id":"old"}')
            a=plan69.stop_evidence(p);self.assertEqual(a['task_id'],'old');self.assertEqual(a,plan69.stop_evidence(p))
    def test_only_plan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch('plan69.subprocess.run',return_value=Mock(stdout='{"status":"PLAN_ONLY_PASSED","motion_authorized":false}',stderr='')) as r:
                self.assertEqual(plan69.request_plan(p,p,[1.,2.,0.],p/'map.zip')['status'],'PLAN_ONLY_PASSED')
                cmd=r.call_args.args[0];self.assertEqual(cmd[2],'plan');self.assertNotIn('--execute-sim',cmd);self.assertNotIn('--resume-from',cmd)
    def test_unexpected_permission(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with patch('plan69.subprocess.run',return_value=Mock(stdout='{"motion_authorized":true}',stderr='')):
                with self.assertRaises(RuntimeError):plan69.request_plan(p,p,[1.,2.,0.],p/'map.zip')
    def test_frontier_first(self):
        with patch('plan69.proposals',return_value=([0,0,0],[[1,0,0]])),patch('plan69.transit') as t:
            self.assertEqual(plan69.rank(None,None,None)[3],'FRONTIER');t.assert_not_called()
    def test_transit_fallback(self):
        with patch('plan69.proposals',return_value=([0,0,0],[])),patch('plan69.transit',return_value=[[1,0,0]]):
            self.assertEqual(plan69.rank(None,None,None)[3],'TRANSIT')
if __name__=='__main__':unittest.main()
