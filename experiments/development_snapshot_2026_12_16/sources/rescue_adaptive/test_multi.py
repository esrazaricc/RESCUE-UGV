import contextlib,io,json,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import run

class Multi(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.cases=[dict(id=f'victim_0{i}',goal=[i*4,0,0],target=[i*4+2,0]) for i in (1,2,3)]
        self.p=[0,0]
        self.calls=[]
    def simulate(self,mode='--execute-sim',skip='',bad='',halt='',drift=False):
        def probe(folder,c,p,execute,initial,origin):
            self.calls.append((c['id'],execute,initial,origin))
            if c['id']==skip:return dict(result='NO_VALID_GOAL',sent=0)
            if not execute:return dict(result='PLAN_OK',sent=0)
            self.p=c['goal'][:2]
            if drift:self.p[0]+=1
            return dict(result='TF_STALE' if c['id']==halt else 'POSE_ODOM_STOPPED',sent=1)
        (self.d/'scene.json').write_text(json.dumps(dict(world='w',targets=self.cases,start=[0,0])))
        with patch('run.truth',lambda w:self.p),patch('run.probe',probe),patch('run.capture',lambda d,x:dict(consistent=d.name!=bad)),patch('builtins.input',return_value='GIT') as prompt,contextlib.redirect_stdout(io.StringIO()):
            rc=run.main(self.d,'w',mode)
        self.assertEqual(prompt.call_count,int(mode!='plan'))
        self.ids=[json.loads(line)['id'] for line in (self.d/'alerts.jsonl').read_text().splitlines()]
        return rc
    def test_three(self):
        self.assertEqual(self.simulate(),0)
        self.assertEqual(self.ids,[c['id'] for c in self.cases])
        self.assertEqual([x[2] for x in self.calls],[True,True,False,False,False,False])
    def test_plan(self):
        self.assertEqual(self.simulate('plan'),0)
        self.assertFalse(self.ids)
        self.assertFalse(any(x[1] for x in self.calls))
        self.assertEqual(self.calls[-1][-1],[8,0,0])
    def test_no_route(self):
        self.assertEqual(self.simulate(skip='victim_01'),1)
        self.assertEqual(self.ids,['victim_02','victim_03'])
    def test_review(self):
        self.assertEqual(self.simulate(bad='victim_02'),1)
        self.assertEqual(self.ids,['victim_01','victim_03'])
    def test_halt(self):
        self.assertEqual(self.simulate(halt='victim_02'),1)
        self.assertEqual(self.ids,['victim_01'])
        self.assertEqual(len(self.calls),4)
    def test_position(self):
        self.assertEqual(self.simulate(drift=True),1)
        self.assertFalse(self.ids)
    def test_duplicate(self):
        self.cases[2]=self.cases[0]
        with self.assertRaises(ValueError):run.validate(self.cases)
    def test_same_place(self):
        self.cases[2]=dict(self.cases[0],id='victim_03')
        with self.assertRaises(ValueError):run.validate(self.cases)
    def test_bend(self):
        self.cases[0]['bend']=[1,1,0]
        self.assertEqual(self.simulate(),0)
        self.assertEqual(len(self.ids),3)
        self.assertEqual(len([x for x in self.calls if x[1]]),4)
    def test_bend_halt(self):
        self.cases[0]['bend']=[1,1,0]
        self.assertEqual(self.simulate(halt='victim_01'),1)
        self.assertFalse(self.ids)
    def test_alternate(self):
        self.cases[0]['alternatives']=[[6,2,-1.57]]
        self.assertEqual(self.simulate(skip='victim_01'),1)
        self.assertEqual(self.calls[1][0],'victim_01')
    def test_route_search(self):
        from routes import select
        from go import path_ok
        import numpy as np
        grid=np.zeros((640,640),np.int8)
        grid[310:330,315:325]=100
        c=dict(id='mock',target=[5.,0.],goal=[3.,0.,0.])
        select(grid,[-3.,0.],c)
        self.assertNotEqual(c['direct'],'FREE')
        self.assertEqual(path_ok((grid,(-16,-16),.05),[[-3.,0.],c['bend'][:2],c['goal'][:2]],c['goal']),'FREE')
    def test_corridor_motion(self):
        self.cases[2]['via']=[[9.,0.,0.],[10.,0.,0.]]
        self.assertEqual(self.simulate(),0)
        self.assertEqual(len(self.ids),3)
        self.assertEqual(sum(c[1] for c in self.calls),5)
    def test_corridor_abort(self):
        self.cases[2]['via']=[[9.,0.,0.],[10.,0.,0.]]
        self.assertEqual(self.simulate(halt='victim_03'),1)
        self.assertEqual(len(self.ids),2)
        self.assertEqual(sum(c[1] for c in self.calls),3)
    def test_corridor_preview(self):
        self.cases[2]['via']=[[9.,0.,0.],[10.,0.,0.]]
        self.assertEqual(self.simulate('plan'),0)
        self.assertFalse(self.ids)
        self.assertFalse(any(c[1] for c in self.calls))
    def test_disconnected(self):
        import numpy as np
        from corridor import corridor
        grid=np.ones((640,640),np.int8)
        grid[260:380,100:210]=0
        grid[260:380,430:540]=0
        with self.assertRaisesRegex(ValueError,'SOUTH_DISCONNECTED'):corridor(grid,[-8.,0.],[8.,0.])
