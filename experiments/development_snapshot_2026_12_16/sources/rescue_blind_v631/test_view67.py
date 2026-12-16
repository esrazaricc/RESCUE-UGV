import unittest
from observe67 import *
class View(unittest.TestCase):
    def test_view(self):
        self.assertTrue(in_view([0,0,0],[10,0],.6))
        self.assertFalse(in_view([0,0,math.pi],[10,0],.6))
        self.assertFalse(in_view([0,0,0],[2.6,0],.6))
    def test_projection(self):
        np.testing.assert_allclose(project([[1,2,0],Rotation.from_euler('z',90,degrees=True).as_quat()],[3,0,0]),[1,5])
    def test_old(self):
        folder=Path(__import__('os').environ.get('V64_TEST_PATH',ROOT/'runs/v631_20261214_232013'))
        base=folder/'supervisor' if (folder/'supervisor').exists() else Path.home()/'.rescue_nav_tasks'
        mem=memory(folder,base)
        a,m=load_snap(base/(mem['task']+'.snapshot.zip'))
        hint=session(mem,mem['old_tf'],mem['old_odom'],m)
        with np.load(folder/'cost3.npz') as z:cm=Cost(z['grid'],float(z['resolution']),z['origin'])
        pose,opts=candidates(a,m,hint,mem['radius'],cm)
        self.assertTrue(opts)
        self.assertTrue(all(in_view(g,hint,mem['radius']) and math.dist(pose[:2],g[:2])<=1.41 for g in opts))
        self.assertEqual(2,mem['frames'])
        cm.g[:]=254
        self.assertFalse(candidates(a,m,hint,mem['radius'],cm)[1])
        with self.assertRaises(ValueError):session(mem,mem['old_tf'],mem['old_odom'],dict(m,receipt_clock_ns=0))
        with self.assertRaises(ValueError):session(mem,mem['old_tf'],mem['old_odom'],dict(m,map_chassis_xyz=[99,99,0]))
class Replay(unittest.TestCase):
    def test_link(self):
        import os
        folder=Path(os.environ['V64_TEST_PATH'])
        src=Path(os.environ['MULTI_TEST_PATH'])
        mem=memory(folder,folder/'supervisor')
        hint=project(mem['old_tf'],mem['odom'])
        m=read(src/'MAP_REPORT.json')
        q=linked(mem,hint,m,src)
        print(q)
        self.assertFalse(q['motion_authorized'])
        self.assertEqual(len(q['rows']),len(q['other_candidates'])+1)
        with self.assertRaises(ValueError):linked(mem,[999,999],m,src)
        with self.assertRaises(ValueError):linked(mem,hint,dict(m,receipt_clock_ns=0),src)
        with np.load(folder/'cost3.npz') as z:cm=Cost(z['grid'],float(z['resolution']),z['origin'])
        with np.load(src/'SLAM_MAP.npz') as a:pose,opts=candidates(a,m,hint,q['radius'],cm)
        print('OFFLINE',len(opts),math.dist(pose[:2],hint))
        self.assertTrue(opts)
        self.assertTrue(all(in_view(g,hint,q['radius']) for g in opts))

class Admission(unittest.TestCase):
    def setUp(self):
        import os,tempfile,shutil
        from recovery67 import Task,admit
        self.admit=admit
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        base=root/'state'
        f=Path(os.environ['V64_TEST_PATH'])
        shutil.copytree(f/'supervisor',base)
        mem=memory(f,base)
        src=Path(os.environ['VIEW_TEST_PATH'])
        q=read(src/'review.json')
        plan=next(p for p in [json.loads(x.read_text().splitlines()[-1]) for x in src.glob('*.out')] if p['status']=='PLAN_ONLY_PASSED')
        task=Task(base,mem['task'])
        snap=base/(mem['task']+'.snapshot.zip')
        mem['report']['stopped_snapshot']=str(snap)
        task.publish(mem['report'])
        Task(base,plan['task_id']).publish(plan)
        self.task=task
        self.args=[base,mem,plan,plan['goal'],snap,q,root,time.monotonic()]
    def test_accept(self):
        lock=self.task.interlock.read_bytes()
        self.admit(*self.args)
        self.assertEqual(self.task.interlock.read_bytes(),lock)
        self.assertEqual(self.task.read()['recovery'][-1]['goal'],self.args[3])
        self.assertFalse(self.task.read()['motion_authorized'])
    def reject(self):
        raw=self.task.status.read_bytes()
        with self.assertRaises(ValueError):self.admit(*self.args)
        self.assertEqual(self.task.status.read_bytes(),raw)
    def test_expired(self):
        self.args[-1]-=30
        self.reject()
    def test_wrong_goal(self):
        self.args[3]=[0,0,0]
        self.reject()
    def test_wrong_lock(self):
        self.task.interlock.write_text('{"task_id":"other"}')
        self.reject()
    def test_bad_snapshot(self):
        self.args[4].write_bytes(b'bad')
        self.reject()
    def test_candidate_too_close(self):
        self.args[5]['rows'][0]['hint_map']=self.args[3][:2]
        self.reject()
