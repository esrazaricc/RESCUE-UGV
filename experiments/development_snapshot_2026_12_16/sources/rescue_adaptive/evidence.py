import numpy as np
import time

def pixels(msg):
    enc=msg.encoding.lower()
    if enc in ('rgb8','bgr8','rgba8','bgra8'):
        c=4 if 'a' in enc else 3
        im=np.ndarray((msg.height,msg.width,c),dtype='u1',buffer=bytes(msg.data),strides=(msg.step,c,1))[:,:,:3]
        return im[:,:,::-1] if enc.startswith('b') else im
    typ={'16uc1':'u2','mono16':'u2','32fc1':'f4'}[enc]
    dt=np.dtype(('>' if msg.is_bigendian else '<')+typ)
    return np.ndarray((msg.height,msg.width),dtype=dt,buffer=bytes(msg.data),strides=(msg.step,dt.itemsize)).astype(float)

def analyze(rgb,kelvin,depth,d,expected):
    # Sensors are co-located in this SDF. Use thermal pixels only as supporting evidence.
    if rgb.shape!=(240,320,3) or depth.shape!=(240,320) or kelvin.shape!=depth.shape:raise ValueError('IMAGE_SHAPE')
    y,x=np.ogrid[:240,:320]
    mask=(kelvin>=303)&(kelvin<315)&(abs(x-160)<80)&(abs(y-120)<50)
    valid=mask&np.isfinite(depth)&(depth>.10)&(depth<30)
    z=float(np.median(depth[valid])) if valid.sum()>=20 else None
    if d is not None:
        import zlib,struct
        def save(name,img):
            def block(k,b):
                return struct.pack('>I',len(b))+k+b+struct.pack('>I',zlib.crc32(k+b))
            raw=b''.join(b'\x00'+row.tobytes() for row in img)
            (d/name).write_bytes(b'\x89PNG\r\n\x1a\n'+block(b'IHDR',struct.pack('>2I5B',320,240,8,2,0,0,0))+block(b'IDAT',zlib.compress(raw))+block(b'IEND',b''))
        save('rgb.png',rgb)
        c=np.clip((kelvin-290)/20,0,1)
        save('thermal.png',(np.stack([c,c**2,1-c],axis=-1)*255).astype('u1'))
        c=np.nan_to_num(np.clip(depth/5,0,1))
        save('depth.png',(np.stack([c,c,c],axis=-1)*255).astype('u1'))
        np.savez_compressed(d/'sensors.npz',rgb=rgb,thermal_k=kelvin,depth_m=depth)
    return dict(warm_valid=int(valid.sum()),depth_m=z,expected_m=expected,
                consistent=z is not None and abs(z-expected)<=.35)

def capture(d,expected):
    import rclpy
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    rclpy.init(args=[])
    n=rclpy.create_node('rescue_arrival_snapshot')
    cache={k:{} for k in ['camera','depth','thermal']}
    def cb(m,k):
        stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec
        if stamp<=0:return
        cache[k][stamp]=m
        if len(cache[k])>20:del cache[k][min(cache[k])]
    try:
        for k in cache:n.create_subscription(Image,'/rescue_ugv/'+k,lambda m,k=k:cb(m,k),qos_profile_sensor_data)
        limit=time.monotonic()+15
        while time.monotonic()<limit:
            rclpy.spin_once(n,timeout_sec=.15)
            shared=set.intersection(*(set(a) for a in cache.values()))
            if len(shared)>=5:break
        if len(shared)<5:return dict(consistent=False,reason='SYNC_MISSING',counts={k:len(v) for k,v in cache.items()})
        rows=[]
        for ts in sorted(shared)[-5:]:
            rgb,depth,th=[cache[k][ts] for k in ('camera','depth','thermal')]
            z=pixels(depth)*(1 if depth.encoding.lower()=='32fc1' else .001)
            r=analyze(pixels(rgb),pixels(th)*.01,z,d if ts==max(shared) else None,expected)
            rows.append(dict(stamp_ns=ts,**r))
        try:
            from shadow import sample
            extra=sample(n,d,pixels)
        except Exception as exc:
            extra=dict(error=repr(exc))
        print('V6 KAYIT',extra,flush=True)
        return dict(consistent=sum(r['consistent'] for r in rows)>=4,frames=rows,shadow=extra)
    finally:
        n.destroy_node();rclpy.shutdown()
