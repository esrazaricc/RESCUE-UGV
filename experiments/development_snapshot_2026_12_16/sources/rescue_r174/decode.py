import numpy as np
def pixels(m,key):
    enc=m.encoding.lower()
    supported={'rgb':('rgb8','bgr8','rgba8','bgra8'),'depth':('32fc1','r_float32'),'thermal':('16uc1','mono16','l_uint16')}
    if (m.height,m.width)!=(240,320) or enc not in supported[key]:raise ValueError((key,enc,m.height,m.width))
    dt=np.dtype(dict(rgb='u1',depth='f4',thermal='u2')[key])
    n=(4 if 'a' in enc else 3) if key=='rgb' else 1
    ar=np.ndarray((240,320,n),dtype=dt.newbyteorder('>' if m.is_bigendian else '<'),buffer=m.data,
                  strides=(m.step,n*dt.itemsize,dt.itemsize)).astype(dt)
    if key!='rgb':return ar[:,:,0]
    return ar[:,:,2::-1].copy() if enc.startswith('bgr') else ar[:,:,:3].copy()

