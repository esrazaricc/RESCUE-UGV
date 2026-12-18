"""Read-only Gazebo Harmonic Image transport adapter. No publishers/services.
API: https://gazebosim.org/api/transport/13/python.html
Image schema: https://github.com/gazebosim/gz-msgs/blob/gz-msgs10/proto/gz/msgs/image.proto
"""
from collections import deque, Counter
from types import SimpleNamespace as NS
import threading, sys

FORMATS={2:('mono16',2),3:('rgb8',3),8:('bgr8',3),13:('32FC1',4)}
TOPICS={k:'/aerial/'+k for k in ('rgb','depth','thermal')}

def adapt_image(m,kind):
    if sys.byteorder!='little': raise ValueError('NATIVE_ENDIAN_UNSUPPORTED')
    if not m.HasField('header') or not m.header.HasField('stamp'):raise ValueError('NATIVE_HEADER_MISSING')
    sec=int(m.header.stamp.sec);nano=int(m.header.stamp.nsec)
    if sec<0 or not 0<=nano<10**9 or sec*10**9+nano<=0:raise ValueError('NATIVE_STAMP_INVALID')
    names=[v for p in m.header.data if p.key=='frame_id' for v in p.value]
    if len(set(names))!=1 or not names[0]:raise ValueError('NATIVE_FRAME_ID_INVALID '+repr(names))
    frame=names[0].replace('::','/')
    allowed='aerial_recon/sensor_link/aerial_'+kind
    if frame not in (allowed,allowed+'_optical'):raise ValueError('NATIVE_FRAME_SCOPE '+frame)
    fmt=int(m.pixel_format_type)
    if fmt not in {'rgb':(3,8),'thermal':(2,),'depth':(13,)}[kind]:raise ValueError('NATIVE_PIXEL_FORMAT '+str(fmt))
    enc,bpp=FORMATS[fmt];w=int(m.width);h=int(m.height);step=int(m.step)
    data=bytes(m.data)
    if (h,w)!=(640,640) or step!=w*bpp or len(data)!=h*step:raise ValueError('NATIVE_IMAGE_SHAPE_OR_STRIDE '+repr((h,w,step,len(data))))
    return NS(header=NS(stamp=NS(sec=sec,nanosec=nano),frame_id=frame),height=h,width=w,encoding=enc,is_bigendian=False,step=step,data=data)

class NativeAir:
    def __init__(self):
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image
        self.lock=threading.Lock();self.queues={k:deque(maxlen=8) for k in TOPICS};self.count=Counter();self.drops=Counter();self.latest={};self.errors={};self.node=Node();self.subscribed=[];self.callbacks=[]
        try:
            for k,t in TOPICS.items():
                def cb(m,k=k):
                    try:
                        v=adapt_image(m,k); stamp=v.header.stamp.sec*10**9+v.header.stamp.nanosec
                        with self.lock:
                            q=self.queues[k];self.count[k]+=1;self.latest[k]=stamp
                            if len(q)==q.maxlen:self.drops[k]+=1
                            q.append(v)
                    except Exception as e:
                        with self.lock:self.errors[k]=repr(e)
                self.callbacks.append(cb)
                if not self.node.subscribe(Image,t,cb):raise RuntimeError('NATIVE_SUBSCRIBE_FAILED '+t)
                self.subscribed.append(t)
        except Exception:
            self.close();raise
    def pump(self,receive):
        with self.lock:
            if self.errors:raise RuntimeError('NATIVE_CAMERA_FORMAT '+repr(self.errors))
            data=[(k,v) for k,q in self.queues.items() for v in q]
            for q in self.queues.values():q.clear()
        for k,v in data:receive('aerial',k,v)
    def stats(self):
        with self.lock:return {'counts':dict(self.count),'latest_ns':dict(self.latest),'queue_overwrites':dict(self.drops),'errors':dict(self.errors)}
    def close(self):
        # Do not hold the callback mutex while unsubscribing.
        for t in self.subscribed:
            try:self.node.unsubscribe(t)
            except Exception:pass
        self.subscribed.clear()
