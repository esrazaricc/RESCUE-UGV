import math,unittest,types,json
import numpy as np
from policy import Policy,PROMPT,state
from mission_core import Grid,Track,observation,candidates,path_safe,match_stationary
from record_utils import decode
from spin_policy import scan_gate

class Test(unittest.TestCase):
    def setUp(self):self.p=Policy();self.lang=self.p.language(PROMPT)
    def test_prompt(self):
        self.assertEqual(self.p.intent(PROMPT)[0],'FIND_APPROACH_REPORT')
        self.assertEqual(self.p.intent('Kazazedeyi bul ve konumunu bildir.')[0],'FIND_REPORT')
        self.assertEqual(self.p.intent('Enkaz içinde yaralıyı bul, emniyetli biçimde yaklaş ve koordinatını paylaş.')[0],'FIND_APPROACH_REPORT')
    def test_stop_and_unsupported(self):
        for s in ['Dur.','Görevi iptal et, hareket etme.','Sola dön.','Kazazedeyi bulma.','Kazazedeyi bul ama yaklaşma.']:
            self.assertIn(self.p.intent(s)[0],('STOP','UNSUPPORTED'))
    def test_sequence(self):
        expected=[('EXPLORE',state()),('VERIFY',state(.9,1)),('VERIFY',state(.9,2)),('APPROACH',state(.9,3,5)),('REPORT',state(.9,3,2)),('STOP',state(.9,3,2,reported=True))]
        for a,s in expected:self.assertEqual(self.p.decide(self.lang,s),a)
    def test_language_changes_action(self):
        s=state(.9,3,5);self.assertEqual(self.p.decide(self.lang,s),'APPROACH');self.assertEqual(self.p.decide(self.p.language('Kazazedeyi bul ve konumunu bildir.'),s),'REPORT')
    def test_track(self):
        b=[{'xyxy':[120,100,180,150],'conf':.9}];d=np.full((240,320),3.,np.float32);o=observation(b,d,[0,0,0]);t=Track()
        for i in range(3):t.update(o,i+1)
        self.assertTrue(t.confirmed());t.update(None,4);self.assertFalse(t.confirmed())
        t.update(o,5)
        with self.assertRaises(ValueError):t.update(o,5)
        bad=observation(b,np.full_like(d,np.nan),[0,0,0]);self.assertIsNone(bad['distance'])
    def test_grid_and_path(self):
        a=np.zeros((100,100),np.uint8);a[:,70]=254;g=Grid(a,.1,[-5,-5]);s=Grid(np.zeros_like(a),.1,[-5,-5],True)
        self.assertTrue(path_safe([[0,0],[.5,0]],g,s));self.assertFalse(path_safe([[0,0],[2.5,0]],g,s))
        b=np.zeros((100,100),np.int16);b[:,55]=-1;self.assertFalse(path_safe([[0,0],[1,0]],g,Grid(b,.1,[-5,-5],True)))
        cs=candidates((0,0,0),g,s,[(0,0)],[],None);self.assertTrue(cs);self.assertEqual(len(self.p.rank([c['features'] for c in cs])),len(cs))
    def test_scan(self):
        self.assertTrue(scan_gate(np.full(360,3.),.1,10,math.pi/180)['ok']);a=np.full(360,3.);a[12]=.5;self.assertFalse(scan_gate(a,.1,10,math.pi/180)['ok'])
    def test_sync(self):
        def msg(v=0.):
            p=types.SimpleNamespace(x=0.,y=0.,z=0.);q=types.SimpleNamespace(x=0.,y=0.,z=0.,w=1.);linear=types.SimpleNamespace(x=v,y=0.);angular=types.SimpleNamespace(z=0.);return types.SimpleNamespace(child_frame_id='rescue_ugv/chassis',pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=p,orientation=q)),twist=types.SimpleNamespace(twist=types.SimpleNamespace(linear=linear,angular=angular)))
        n=1_000_000_000;b={'rgb':[(n+100_000_000,0)],'depth':[(n,0)],'lidar':[(n+50_000_000,0)],'odom':[(n+i*20_000_000,msg()) for i in range(-3,9)]}
        self.assertIsNotNone(match_stationary(b,n+170_000_000,0));b['odom'][4]=(n+20_000_000,msg(.2));self.assertIsNone(match_stationary(b,n+170_000_000,0))
    def test_no_invalid_depth(self):
        self.assertIsNone(observation([],np.ones((240,320)),[0,0,0]))
        self.assertIsNone(observation([{'xyxy':[1,1,30,30],'conf':.64}],np.ones((240,320)),[0,0,0]))
if __name__=='__main__':unittest.main()
