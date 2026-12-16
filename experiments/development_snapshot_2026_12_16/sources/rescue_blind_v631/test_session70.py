import hashlib,json,os,sys,tempfile,time,unittest,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'nav'/'supervisor_nav'))
from supervisor70 import verify,SessionTask
from types import SimpleNamespace

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.old='blind-123456789abc';self.boot='test-boot';self.btime=int(time.time())-60
        self.lock=self.base/'stop_interlock.json';self.lock.write_text(json.dumps({'task_id':self.old}));self.sha=hashlib.sha256(self.lock.read_bytes()).hexdigest()
        self.old_snap=self.base/(self.old+'.snapshot.zip');self.old_snap.write_bytes(b'old snapshot')
        self.report=self.base/(self.old+'.json');self.d=dict(task_id=self.old,status='STOPPED_ALTERNATIVE_PLANNED',final_idle_verified=True,terminal_stop={'verified':True},motion_authorized=False,action_status=5,victim=None,stopped_snapshot=str(self.old_snap),stopped_snapshot_sha256=hashlib.sha256(self.old_snap.read_bytes()).hexdigest(),arrival_clock_ns=3863600000000)
        self.save();os.utime(self.lock,(self.btime-100,self.btime-100));self.snap=self.base/'new.zip';self.make_snap(300000000000)
    def save(self):
        self.report.write_text(json.dumps(self.d));os.utime(self.report,(self.btime-100,self.btime-100))
    def make_snap(self,clock):
        with zipfile.ZipFile(self.snap,'w') as z:z.writestr('MAP_REPORT.json',json.dumps({'frame_id':'map','receipt_clock_ns':clock}))
    def check(self):return verify(self.base,self.old,self.sha,self.snap,self.boot,(self.boot,self.btime))
    def test_verified_new_epoch(self):
        ev,_=self.check();self.assertLess(ev['new_clock_ns'],ev['old_clock_ns']);self.assertEqual(self.lock.read_text(),json.dumps({'task_id':self.old}))
    def test_no_reset(self):
        self.make_snap(4000000000000)
        with self.assertRaisesRegex(ValueError,'NEW_SIM_CLOCK_NOT_RESET'):self.check()
    def test_same_boot_lock(self):
        os.utime(self.lock,None)
        with self.assertRaisesRegex(ValueError,'OLD_STOP_NOT_BEFORE_CURRENT_BOOT'):self.check()
    def test_unverified_stop(self):
        self.d['final_idle_verified']=False;self.save()
        with self.assertRaisesRegex(ValueError,'PREVIOUS_STOP_NOT_VERIFIED'):self.check()
    def test_changed_lock(self):
        self.lock.write_text('{}')
        with self.assertRaisesRegex(ValueError,'OLD_LOCK_HASH_MISMATCH'):self.check()
    def test_changed_snapshot(self):
        self.old_snap.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'OLD_STOP_SNAPSHOT_INVALID'):self.check()
    def test_wrong_boot(self):
        with self.assertRaisesRegex(ValueError,'BOOT_ID_MISMATCH'):verify(self.base,self.old,self.sha,self.snap,'wrong',(self.boot,self.btime))
    def test_transfer_only_at_dispatch(self):
        from unittest.mock import patch
        a=SimpleNamespace(old_task=self.old,old_sha=self.sha,snapshot=self.snap,boot_id=self.boot,request=self.base/'req.json')
        t=SessionTask(self.base,'new-test',a)
        with patch('supervisor70.boot_evidence',return_value=(self.boot,self.btime)):
            t.validate_restart(None,self.snap,[1.,0.,0.],None)
            self.assertEqual(json.loads(self.lock.read_text())['task_id'],self.old)
            t.arm_motion()
            self.assertEqual(json.loads(self.lock.read_text())['task_id'],'new-test')
            self.assertEqual(json.loads((self.base/'new-test.old_stop.json').read_text())['task_id'],self.old)

if __name__=='__main__':unittest.main()
