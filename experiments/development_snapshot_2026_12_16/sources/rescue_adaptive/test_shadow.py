import unittest,tempfile,json,numpy as np
from pathlib import Path
from replay_v6 import replay
class Recorder(unittest.TestCase):
    def test_inputs(self):
        class Fake:
            def add_odometry(self,*x):self.last=x[0]
            def step(self,t,**kw):
                assert self.last>=t
                assert set(kw['sensor_stamps_ns'].values())=={t}
                assert kw['thermal'].dtype==np.uint16
                return dict(targets=[],t=t)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            (p/'v6_odom.json').write_text(json.dumps([[n] for n in (11,15,19)]))
            for i,t in enumerate([12,16]):
                np.savez(p/f'v6_{i}.npz',stamp_ns=t,thermal=np.array([30000],dtype='uint16'),depth=np.ones(1),rgb=np.zeros(1))
            replay(Fake(),p,json.dumps)
            self.assertEqual([json.loads(x)['t'] for x in (p/'v6_output.jsonl').read_text().splitlines()],[12,16])
