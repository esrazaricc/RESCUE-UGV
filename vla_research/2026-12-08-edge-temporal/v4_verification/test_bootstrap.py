import math,unittest
from pathlib import Path
import numpy as np
from mission_core import Grid,path_safe
from spin_policy import map_gate
from bootstrap_guard import sparse_unknown_spin,spin_allowed
class TestBootstrap(unittest.TestCase):
    def setUp(self):
        base=Path(__file__).parent/'replay_v2'
        self.data=[np.load(base/(name+'_map.npz')) for name in ('global','slam','local')]
        self.g=[Grid(d['grid'],d['res'],d['origin'],i==1) for i,d in enumerate(self.data)]
        self.p=(*self.data[0]['xy'],0.)
        self.op=(*self.data[2]['xy'],0.)
        self.sc=np.load(base/'lidar.npz')
    def eval(self,**kw):
        opts=dict(ranges=self.sc['ranges'],rmin=float(self.sc['range_min']),rmax=float(self.sc['range_max']),increment=float(self.sc['angle_increment']),geometry_ok=True,age_sim=.1,age_wall=.1)
        opts.update(kw)
        return sparse_unknown_spin(self.g,self.p,self.op,**opts)
    def test_actual_recorded_geometry(self):
        self.assertFalse(map_gate(self.g[1].a,self.g[1].res,self.g[1].origin,self.p[:2],True)['ok'])
        v=self.eval();self.assertTrue(v['ok'],v);self.assertEqual(v['unknown_cells'],11);self.assertFalse(v['path_permission'])
        self.assertFalse(path_safe([self.p[:2],[.5,0]],self.g[0],self.g[1]))
    def test_bad_scan(self):
        a=self.sc['ranges'].copy();a[0]=.9;self.assertFalse(self.eval(ranges=a)['ok'])
        a=self.sc['ranges'].copy();a[0]=np.nan;self.assertFalse(self.eval(ranges=a)['ok'])
        self.assertFalse(self.eval(ranges=self.sc['ranges'][:300])['ok'])
    def test_stale_or_bad_tf(self):
        for kw in ({'geometry_ok':False},{'age_sim':.31},{'age_wall':2.51}):
            self.assertFalse(self.eval(**kw)['ok'])
    def test_obstacle_unknown_and_inflation(self):
        for i,v in ((0,254),(0,255),(2,253),(1,100),(1,50)):
            old=self.g[i].a.copy();r,c=self.g[i].cell(self.p[:2] if i!=2 else self.op[:2])
            # Insert obstacle near the center, not at center.
            self.g[i].a[r,c+3]=v;self.assertFalse(self.eval()['ok'],(i,v));self.g[i].a[:]=old
        r,c=self.g[1].cell(self.p[:2]);self.g[1].a[r-3:r+4,c-3:c+4]=-1
        self.assertFalse(self.eval()['ok'])
    def test_no_mutation(self):
        before=[g.a.copy() for g in self.g];self.eval()
        for g,a in zip(self.g,before):np.testing.assert_array_equal(g.a,a)
    def test_combination_gate(self):
        g={'global':{'ok':True},'local':{'ok':True},'slam':{'ok':False},'sensor_support':{'ok':True}}
        self.assertTrue(spin_allowed(g));g['local']['ok']=False;self.assertFalse(spin_allowed(g))
if __name__=='__main__':unittest.main()
