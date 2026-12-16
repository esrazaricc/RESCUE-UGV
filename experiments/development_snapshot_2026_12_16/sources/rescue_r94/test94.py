from capture import *
from types import SimpleNamespace
from policy import evaluate
with tempfile.TemporaryDirectory() as td,np.load('demo.npz') as z:
    path=Path(td)/'f.npz'
    p=subprocess.Popen([sys.executable,'-Bu','worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        assert reply(p)=='READY'
        for j,locked,expected,shadow in [(0,False,'NO_CHANGE','MONITOR_ONLY'),(1,False,'NO_CHANGE','MONITOR_ONLY'),(2,False,'CHANGE','STOP'),(1,True,'NO_CHANGE','STOP'),(1,False,'UNKNOWN','HOLD')]:
            data={k:z[f'0_{j}_{k}'] for k in ('rgb','depth','thermal','lidar')}
            if expected=='UNKNOWN':data['lidar'][:]=np.nan
            np.savez(path,**data,geometry=z['geo'][j],times=z['times'][j],locked=locked)
            p.stdin.write(str(path)+'\n')
            p.stdin.flush()
            r=json.loads(reply(p))
            print('REPLAY',r['change'],r['shadow'],r['reason'])
            assert r['change']==expected and r['shadow']==shadow and not r['motion_authorized']
        arr=data['rgb']
        msg=SimpleNamespace(encoding='bgr8',width=320,height=240,step=964,is_bigendian=False,data=np.pad(arr[:,:,::-1].reshape(240,960),((0,0),(0,4))).tobytes())
        assert np.array_equal(image('rgb',msg),arr)
    finally:
        p.stdin.close()
        p.wait(5)
buf={k:[(500*MS,None)] for k in topics}
assert match(buf,Counter(),500*MS)
assert not match(buf,Counter(rgb=500*MS),500*MS)
assert not match(buf,Counter(),1501*MS)
buf['odom']=[(399*MS,None)]
assert not match(buf,Counter(),500*MS)
assert evaluate('Hemen dur.','VERIFY','NO_CHANGE')[0]=='STOP'
print('R94 REPLAY OK')
