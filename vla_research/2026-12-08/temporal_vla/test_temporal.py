import unittest,tempfile,json
from pathlib import Path
import numpy as np
import torch
from temporal import TemporalVLA,DIM,START,ACTIONS,text_tokens,INSTRUCTION
from trajectory import inspect
from features import depth_features,box_features,scan_features
class Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(1);torch.set_num_threads(2)
    def test_causal(self):
        m=TemporalVLA().eval();x=torch.randn(1,4,DIM);t=text_tokens(INSTRUCTION)[None];p=torch.tensor([[START,0,1,2]]);a,_=m(x,t,p);x[:,3]+=100;b,_=m(x,t,p);torch.testing.assert_close(a[:,:3],b[:,:3]);self.assertEqual(a.shape,(1,4,8))
    def test_stream(self):
        m=TemporalVLA().eval();x=torch.randn(1,4,DIM);t=text_tokens(INSTRUCTION)[None];p=torch.tensor([[START,0,1,2]]);a,_=m(x,t,p);h=None;parts=[]
        for i in range(4):b,h=m(x[:,i:i+1],t,p[:,i:i+1],h);parts.append(b)
        torch.testing.assert_close(a,torch.cat(parts,1))
    def test_gradient(self):
        m=TemporalVLA();x=torch.randn(1,3,DIM);y,_=m(x,text_tokens(INSTRUCTION)[None],torch.tensor([[START,0,1]]));loss=torch.nn.functional.cross_entropy(y[0],torch.tensor([0,1,2]));loss.backward();self.assertTrue(m.memory.weight_hh_l0.grad.abs().sum()>0)
    def test_empty_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):inspect(t)
    def test_depth(self):self.assertEqual(depth_features(np.full((240,320),np.nan)).sum(),0)
    def test_box(self):self.assertEqual(box_features([],np.zeros((240,320,3)),None).sum(),0)
    def test_no_history(self):
        m=TemporalVLA().eval();x=torch.randn(1,3,DIM);t=text_tokens(INSTRUCTION)[None];p=torch.tensor([[START,0,1]]);a,_=m(x,t,p,mode='no_history');x[:,0]+=100;b,_=m(x,t,p,mode='no_history');torch.testing.assert_close(a[:,1:],b[:,1:])
if __name__=='__main__':unittest.main()
