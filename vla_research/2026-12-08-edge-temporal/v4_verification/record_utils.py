import math
import numpy as np
def stamp(m):return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def relative(p,o):
    x,y,a,v,w=p;ox,oy,oa,_,_=o; dx,dy=x-ox,y-oy
    return [math.cos(oa)*dx+math.sin(oa)*dy,-math.sin(oa)*dx+math.cos(oa)*dy,wrap(a-oa),v,w]
def pose(m):
    p=m.pose.pose.position;q=m.pose.pose.orientation;v=m.twist.twist
    if m.child_frame_id!='rescue_ugv/chassis':raise ValueError('odom child frame')
    a=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));r=[p.x,p.y,a,v.linear.x,v.angular.z]
    if not np.isfinite(r).all():raise ValueError('odom nonfinite')
    return r

def decode(m):
    formats={'rgb8':('u1',3),'bgr8':('u1',3),'32FC1':('f4',1),'mono16':('u2',1),'16UC1':('u2',1)}
    if m.encoding not in formats:raise ValueError('encoding '+m.encoding)
    dt,n=formats[m.encoding];dt=np.dtype(dt).newbyteorder('>' if m.is_bigendian else '<');width=m.width*n*dt.itemsize
    if m.height<=0 or m.width<=0 or m.step<width or len(m.data)<m.height*m.step:raise ValueError('image layout')
    a=np.frombuffer(bytes(m.data),np.uint8)[:m.height*m.step].reshape(m.height,m.step)[:,:width].copy().view(dt).reshape(m.height,m.width,n).astype(dt.newbyteorder('='),copy=False)
    if m.encoding=='bgr8':return a[:,:,::-1].copy()
    return a[:,:,0] if n==1 else a

