import unittest, json, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rescue_frame_policy as fp
class FrameTests(unittest.TestCase):
    def test_identity(self):np.testing.assert_allclose(fp.project([1,2,3],[0,0,0],[0,0,0,1]),[1,2,3])
    def test_rotation_translation(self):np.testing.assert_allclose(fp.project([1,0,0],[4,5,0],Rotation.from_euler('z',90,degrees=True).as_quat()),[4,6,0],atol=1e-8)
    def test_map_shift_is_not_identity(self):
        a=[2.872,12.075,.033];b=[2.658,11.97,.018];self.assertTrue(fp.assoc(a,b));self.assertTrue(fp.changed(fp.project(a,[0,0,0],[0,0,0,1])[:2],fp.project(b,[1,0,0],[0,0,0,1])[:2]))
    def test_association_reject(self):self.assertFalse(fp.assoc([0,0,0],[.76,0,0]))
    def test_preflight(self):self.assertTrue(fp.changed([0,0],[.11,0],fp.PREFLIGHT_M));self.assertFalse(fp.changed([0,0],[.09,0],fp.PREFLIGHT_M))
    def test_nonfinite(self):
        with self.assertRaises(ValueError):fp.project([float('nan'),0,0],[0,0,0],[0,0,0,1])
    def test_recorded_resume(self):
        p=Path(os.environ['RESCUE_REPLAY_DIR']);r=json.loads((p/'VERIFY_REPORT.json').read_text());f=json.loads((p/'LIVE_TRACK.json').read_text());poses=json.loads((p/'observer/ODOM_TF_SAMPLES.json').read_text());x=fp.resume_data(r,f,poses);self.assertEqual(x['hint_odom'],[2.658,11.97,.018]);self.assertEqual(x['stamp_ns'],1382260000000)
        r['stop_error']='unresolved'
        with self.assertRaises(ValueError):fp.resume_data(r,f,poses)
    def test_recorded_track(self):
        p=Path(os.environ['RESCUE_REPLAY_DIR']);rows=json.loads((p/'observer/GROUND_LIVE_REPORT.json').read_text())['samples'];tracks=[t for row in rows for t in row['result']['targets'] if t['target_id']=='T0001' and t['observed_this_frame']];self.assertEqual(len(tracks),14);a=tracks[0]['position']['estimated_center']['odom']['xyz_m'];self.assertTrue(all(fp.assoc(a,t['position']['estimated_center']['odom']['xyz_m']) for t in tracks));self.assertFalse(any(t['verification']['confirmed'] for t in tracks))
if __name__=='__main__':unittest.main()
