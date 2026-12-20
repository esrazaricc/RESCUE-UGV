import tempfile, json,urllib.request
from pathlib import Path
import numpy as np
import alerts77 as a
def test():
    s=a.initial('test','LIVE');sent=[]
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)
        for _ in range(3):
            a.notify(p,s,lambda k,v:sent.append(v),'T',[2.0,0.],'CANDIDATE')
        assert len(sent)==len(s['events'])==1
        server=a.serve(p)
        try:
            assert json.load(urllib.request.urlopen('http://127.0.0.1:8774/data'))['events'][0]['xy']==[2.,0.]
            assert b'AudioContext' in urllib.request.urlopen('http://127.0.0.1:8774/').read()
        finally:server.shutdown();server.server_close()
    raw=dict(rgb=np.zeros((240,320,3),np.uint8),thermal=np.zeros((240,320),np.uint16),depth=np.full((240,320),1.64))
    raw['thermal'][100:120,150:170]=30800
    boxes=[dict(box=[150,100,170,120],confidence=.9)]
    track=dict(xy=[2,0],views=['x','y'],sensor_hits=2)
    rows=[(raw,boxes,[0,0,0],i,'test') for i in range(3)]
    def evaluate(ok=True):return a.assess('T',{'T':track},rows,ok)
    assert evaluate()['sim_verified'] and evaluate()['unique_inputs']==1
    assert not evaluate(False)['sim_verified']
    track['xy']=[4.,1.]
    assert not evaluate()['sim_verified']
    track['xy']=[2,0];track['sensor_hits']=1
    assert not evaluate()['sim_verified']
    track['sensor_hits']=2;boxes.clear()
    assert not evaluate()['sim_verified']
    print('R77_TEST_OK')
if __name__=='__main__':test()
