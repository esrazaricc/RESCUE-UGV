"""Offline test, no ROS launch and no reads of previous mission records."""
from pathlib import Path
import tempfile
import numpy as np
import r75 as r
from xml.etree import ElementTree as ET

def test():
    with tempfile.TemporaryDirectory() as t:
        rig=r.camera_world(r.B/'v2.sdf',Path(t))
        topics=[s.text for s in ET.parse(rig).findall('world/model/link/sensor/topic')]
        for v in r.VIEWS:
            for k in ('rgb','depth','thermal'):
                assert topics.count('/'+v+'/'+k)==1
    for count in (0,1,5,7,9):
        rows=[]
        for view,offset in r.VIEWS.items():
            raw=dict(rgb=np.zeros((640,640,3),np.uint8),thermal=np.full((640,640),29315,np.uint16),depth=np.full((640,640),29.5))
            for j in range(count):
                x,y=-4+3*(j//3),-3+3*(j%3)
                v=round(319.5-(x-offset)*554.256/29.5)
                u=round(319.5-y*554.256/29.5)
                raw['thermal'][v-4:v+5,u-4:u+5]=30840
            rows.extend(r.blobs(view,10,raw,[]))
        tracks,_=r.fuse(r.project(rows,dict(yaw=0,offset=[0,0])))
        assert len(tracks)==count
        print('SYNTHETIC',count,len(tracks))
    assert not r.fuse([rows[0],rows[0]])[0]
    assert not r.clear_scan(dict(ranges=[.55]*1440,scan_ns=20,speed=0,turn=0),10)
    print('R75_OFFLINE_OK')

if __name__=='__main__':test()
