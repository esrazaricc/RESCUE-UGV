import unittest, tempfile, io, zipfile, os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from features import Encoder,observation,thermal_map,lidar_map
from temporal import DIM,TemporalVLA,text_tokens,INSTRUCTION,START
from trajectory import inspect

class Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)
    def test_checkpoint(self):
        e=Encoder();x=e.image(np.zeros((240,320,3),np.uint8),np.ones((240,320),np.float32));self.assertEqual(x.shape,(480,));self.assertTrue(np.isfinite(x).all())
    def test_thermal(self):
        t=thermal_map(np.full((240,320),30800,np.uint16),'centikelvin');self.assertAlmostEqual(float(t[0,0,0]),(308-273.15)/60,places=5);self.assertEqual(t[1].sum(),4800)
        with self.assertRaises(ValueError):thermal_map(np.ones((2,2)),None)
    def test_lidar(self):
        s=dict(ranges=[1.,np.inf,np.nan],range_min=.1,range_max=30.,angle_min=0.,angle_increment=np.pi/180);m=lidar_map(s);self.assertEqual(m.shape,(3,360));self.assertEqual(m[1,0],1);self.assertEqual(m[2,1],1);self.assertEqual(m[:,2].sum(),0)
    def test_recurrent_equivalence(self):
        # shape/state contract only: random unit-test tensors never used as training data
        m=TemporalVLA().eval();x=torch.randn(1,3,DIM);txt=text_tokens(INSTRUCTION)[None];prev=torch.tensor([[START,0,1]])
        with torch.no_grad():
            y,h=m(x,txt,prev);z=[];state=None
            for i in range(3):
                u,state=m(x[:,i:i+1],txt,prev[:,i:i+1],state);z.append(u)
        torch.testing.assert_close(y,torch.cat(z,1),atol=1e-6,rtol=1e-5);torch.testing.assert_close(h,state,atol=1e-6,rtol=1e-5)
    def test_gradient(self):
        m=TemporalVLA();x=torch.randn(1,2,DIM);x[...,11646:]=1;y,_=m(x,text_tokens(INSTRUCTION)[None],torch.tensor([[START,0]]));y.square().mean().backward()
        for branch in (m.thermal,m.lidar,m.ground,m.gru,m.text):self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in branch.parameters()))
    def test_ablation(self):
        m=TemporalVLA().eval();x=torch.randn(1,2,DIM);t=text_tokens(INSTRUCTION)[None];p=torch.tensor([[START,0]])
        with torch.no_grad():
            for mode in ('full','no_vision','no_history','no_thermal','no_lidar','no_language'):
                y,_=m(x,t,p,mode=mode);self.assertEqual(y.shape,(1,2,8));self.assertTrue(torch.isfinite(y).all())
    def test_no_data(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'No episode.json'):inspect(d)
    @unittest.skipUnless(os.environ.get('MULTI_ZIP'),'real sensor archive not provided')
    def test_real_capture(self):
        with zipfile.ZipFile(os.environ['MULTI_ZIP']) as z:
            e=Encoder();m=TemporalVLA().eval()
            # Real RGB/depth/thermal capture; lidar/odom were not recorded and are NOT fabricated.
            for i in range(8):
                p=f'frame_{i:03d}';im=np.array(Image.open(io.BytesIO(z.read(p+'_rgb.png'))).convert('RGB'));d=np.load(io.BytesIO(z.read(p+'_depth.npy')),allow_pickle=False);t=np.load(io.BytesIO(z.read(p+'_thermal.npy')),allow_pickle=False)
                self.assertTrue(np.isfinite(e.image(im,d)).all());self.assertEqual(thermal_map(t,'centikelvin').shape,(2,60,80))
            # No action predictions are run on incomplete real capture.
if __name__=='__main__':unittest.main()
