from burst import select,ready
from controller import uncertainty,steer,route,stopped
from geometry import inspect_path
import math
def test():
    import hashlib
    from pathlib import Path
    from PIL import Image
    assert hashlib.sha256(Path("section.pgm").read_bytes()).hexdigest()=="52b9382abe980758715963fc5af6823f717fbd6790949a050821d974b93baf04"
    assert Image.open("section.pgm").size==(640,640)
    triple=dict(rgb=1,depth=2,thermal=3)
    times=select({1:triple,2:{"rgb":1},3:triple,1000000001:triple},0,1000000001)
    assert times==[1,3,1000000001] and ready(times,0) and not ready(times,1)
    p=[-10.9465,-4.009,-.97]
    assert uncertainty(p,[.02766175145,.05260903405563,.02281161482])=='Y'
    assert not uncertainty(p,[.04999,.04999,.04999])
    for i,k in enumerate(('X','Y','YAW')):
        for val in [.05,.051,-1,float('nan'),float('inf')]:
            a=[.01]*3;a[i]=val
            assert uncertainty(p,a)==k
    assert uncertainty([0,1,float('nan')],[0]*3)
    assert not stopped(dict(speed=.18,turn=.016))
    assert stopped(dict(speed=.001,turn=.001))
    for dt in (.05,.08,.12):
        q=[-12.77,-1.19,0]
        for k,segments,goal in route():
            cursor=[0]
            for i in range(5500):
                v,w,d=steer(q,segments,goal,cursor)
                assert abs(w)<=(.16 if d<=2 else .32)
                if v==w==0:break
                a=[q[0]+dt*v*math.cos(q[2]),q[1]+dt*v*math.sin(q[2]),q[2]+dt*w]
                assert inspect_path([q[:2],a[:2]],q,a)['passed']
                q=a
            assert d<.07 and v==w==0 and cursor[0]==len(segments)-1
            if dt==.05:print(k,round(i*dt,2),'s',round(d,3),'m')
    assert select({1:triple,6000000000:triple},15000000000,16000000000)==[6000000000]
    from aerial import select as pair,reason
    full={k:1 for k in ('rgb','depth','thermal')}
    b=[{1:full},{1:full}]
    assert pair(b) is None and reason({'x':1},b,[1,2])=='NO_ORDERED_PAIR_WITHIN_2S'
    assert reason({'x':0},b,[1,2])=='MISSING x'
    b[1]={2000000002:full}
    assert pair(b) is None
    b[1]={2000000001:full}
    assert pair(b)==(1,2000000001)
    b[0]={1:{'rgb':1,'depth':1},2:{'thermal':1}}
    assert pair(b) is None and reason({'x':1},b,[1,2])=='NO_SAME_STAMP_TRIPLE'
    print('R65_OFFLINE_CHECK_OK')
if __name__=='__main__':test()
