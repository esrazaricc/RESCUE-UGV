import unittest,tempfile,hashlib,json
from pathlib import Path
from r13 import evidence,root,inventory,outside,rank,np
from guidance13 import buffer
from candidates63 import corrected
class Checks(unittest.TestCase):
    def setUp(self):
        self.rows=inventory()
        self.m=dict(frame_id='map',map_chassis_xyz=[1.440807,-2.900251,0])
        with np.load(root.parent/'capture/SLAM_MAP.npz') as z:self.a=dict(z)
    def test_map(self):
        st={}
        goals=rank(self.a,self.m,self.rows,[],None,st)
        self.assertEqual(st['selected'],'A003')
        self.assertTrue(goals)
        for g in goals:self.assertTrue(outside([self.m['map_chassis_xyz'][:2],g[:2]],self.rows))
    def test_unknown(self):
        self.a['grid'].fill(-1)
        self.assertEqual(rank(self.a,self.m,self.rows,[],None,{}),[])
    def test_detour(self):
        g=np.zeros((180,180),dtype=np.int8)
        g[20:115,85:93]=100
        g[:,155:]=-1
        a=dict(grid=g,resolution=.1,origin_xyz=[0,0,0],origin_quaternion=[0,0,0,1])
        m=dict(frame_id='map',map_chassis_xyz=[6.85,9.45,0])
        rows=[dict(id='T',map_hint=[16,9],radius_m=.4)]
        st={}
        goals=rank(a,m,rows,[],None,st)
        self.assertTrue(goals)
        self.assertGreater(goals[0][1],9.45)
        self.assertGreater(st['queue'][0]['view'][0],9.3)
    def test_costmap(self):
        class Blocked:
            def clearance(self,p):return 0.
        self.assertFalse(rank(self.a,self.m,self.rows,[],Blocked(),{}))
    def test_segment(self):
        self.assertFalse(outside([[-10,-8.621],[12,-8.621]],self.rows))
        self.assertFalse(outside([[0,0],[float('nan'),0]],self.rows))
    def test_yaw(self):
        r=dict(status='BLOCKED',reason='RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE',nav_tangent_rad=-2.22)
        self.assertEqual(corrected(r,[1,2,0],None),[1,2,-2.22])
        self.assertIsNone(corrected(r,[1,2,0],'old'))
    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=Path(tmp)
            tid='blind-000000000000'
            snap=state/(tid+'.snapshot.zip')
            snap.write_bytes(b'sample')
            d=dict(task_id=tid,status='STOPPED_ALTERNATIVE_PLANNED',motion_authorized=False,final_idle_verified=True,terminal_stop=dict(verified=True),action_status=4,stopped_snapshot=str(snap),stopped_snapshot_sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),recovery=[dict(status='PLAN_ONLY_PASSED',goal=[1,2,3])])
            path=state/(tid+'.json')
            path.write_text(json.dumps(d))
            self.assertEqual(evidence(state,tid)[2],[1,2,3])
            snap.write_bytes(b'other')
            with self.assertRaisesRegex(RuntimeError,'SNAPSHOT'):evidence(state,tid)
            path.write_text(json.dumps(dict(d,task_id='different')))
            with self.assertRaisesRegex(RuntimeError,'UNVERIFIED'):evidence(state,tid)
if __name__=='__main__':unittest.main()
