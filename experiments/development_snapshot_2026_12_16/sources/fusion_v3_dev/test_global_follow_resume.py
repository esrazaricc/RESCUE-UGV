import unittest,json,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rescue_global_follow_resume import match,world,path_distance,standoff,repeat,MapGuard,plans
class FollowTests(unittest.TestCase):
    def test_association(self):
        rows=[{'world_xy_m':[1,2],'frame_local_id':'A03'},{'world_xy_m':[5,6],'frame_local_id':'A01'}]
        self.assertEqual(match(rows,[1.1,2])['frame_local_id'],'A03')
        with self.assertRaises(RuntimeError):match(rows,[8,9])
        with self.assertRaises(RuntimeError):match(rows+[{**rows[0]}],[1,2])
    def test_world(self):
        self.assertTrue(np.allclose(world([1,2],{'world_from_map':{'yaw_deg':90,'xy_m':[3,4]}}),[1,5]))
    def test_standoff(self):
        self.assertFalse(standoff([[0,0],[5,0]],[[2,1]]));self.assertTrue(standoff([[0,0],[5,0]],[[2,2]]))
    def test_remaining(self):
        d,p=path_distance([2,.2],[[0,0],[4,0],[4,5]]);self.assertAlmostEqual(d,.2);self.assertTrue(np.allclose(p,[[2,.2],[2,0],[4,0],[4,5]]))
    def test_revisit(self):
        self.assertTrue(repeat([1.2,2],[[1,2]]));self.assertFalse(repeat([2,2],[[1,2]]))
    def test_unknown_and_obstacle(self):
        g=np.zeros((80,80),int);m=MapGuard(g,.1,[0,0],0);self.assertTrue(m.check([[2,2],[4,2]]))
        g[20,30]=-1;self.assertFalse(MapGuard(g,.1,[0,0],0).check([[2,2],[4,2]]))
        g[20,30]=100;self.assertFalse(MapGuard(g,.1,[0,0],0).check([[2,2],[4,2]]))
    @unittest.skipUnless(os.getenv('RESCUE_REPLAY_DIR'),'replay directory not provided')
    def test_actual_initial_prefix(self):
        d=Path(os.environ['RESCUE_REPLAY_DIR']);z=np.load(d/'capture/SLAM_MAP.npz');meta=json.loads((d/'capture/MAP_REPORT.json').read_text());r=json.loads((d.parent/'HEADING_REPORT.json').read_text());rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];pose=meta['map_chassis_xyz'];goals=plans(z['grid'],float(z['resolution']),z['origin_xyz'][:2],rot,pose,r);self.assertEqual(goals[0]['id'],'A01');c=goals[0]['goals'][0];self.assertAlmostEqual(c['guide_progress_m'],3.92,places=2);self.assertTrue(MapGuard(z['grid'],float(z['resolution']),z['origin_xyz'][:2],0).check([pose[:2],[c['x'],c['y']]]))
if __name__=='__main__':unittest.main()
