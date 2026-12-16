import numpy as np
def rotation(q):
    x,y,z,w=np.asarray(q,float)
    if abs(np.linalg.norm(q)-1)>1e-3: raise ValueError('invalid quaternion')
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def decode(m,k):
    enc,dt,ch={'rgb':('rgb8',np.dtype('u1'),3),'depth':('32FC1',np.dtype('f4'),1),'thermal':('mono16',np.dtype('u2'),1)}[k]; width=640*dt.itemsize*ch
    accepted={'thermal':['mono16','16uc1','l_uint16'],'depth':['32fc1','r_float32'],'rgb':['rgb8','bgr8']}[k]
    if m.encoding.lower() not in accepted or (m.width,m.height)!=(640,640) or m.step<width or len(m.data)!=m.step*640: raise ValueError('invalid image '+k)
    raw=np.frombuffer(bytes(m.data),np.uint8).reshape(640,m.step)[:,:width].copy()
    arr=raw.view(dt.newbyteorder('>' if m.is_bigendian else '<')).reshape((640,640,3) if ch==3 else (640,640)).astype(dt,copy=False)
    return arr[:,:,::-1].copy() if m.encoding.lower()=='bgr8' else arr

def alignment(row):
    if row['skew_ms']!=0: raise ValueError('nonexact timestamp')
    a=row['cameras']['depth']
    for b in row['cameras'].values():
        if not np.allclose(a['intrinsics'],b['intrinsics'],atol=.01,rtol=0) or not np.allclose(a['target_from_optical_translation_m'],b['target_from_optical_translation_m'],atol=.001,rtol=0) or not np.allclose(rotation(a['target_from_optical_quaternion_xyzw']),rotation(b['target_from_optical_quaternion_xyzw']),atol=.001,rtol=0): raise ValueError('camera metadata mismatch')

