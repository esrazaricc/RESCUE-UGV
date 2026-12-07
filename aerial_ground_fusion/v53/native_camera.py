"""Native GZ camera receive adapter; does not publish or command any entity."""
from types import SimpleNamespace as NS
import sys


def adapt(msg, kind):
    field = msg.DESCRIPTOR.fields_by_name['pixel_format_type']
    fmt = field.enum_type.values_by_number[msg.pixel_format_type].name
    enc = {'RGB_INT8':'rgb8','BGR_INT8':'bgr8','R_FLOAT32':'32FC1'}.get(fmt)
    if enc not in ({'rgb8','bgr8'} if kind=='rgb' else {'32FC1'}):
        raise ValueError(f'{kind}: native format {fmt}')
    width,height,step=int(msg.width),int(msg.height),int(msg.step)
    data=bytes(msg.data); stamp=msg.header.stamp
    bpp=3 if kind=='rgb' else 4
    if (width,height)!=(640,640) or step<width*bpp or len(data)!=height*step or stamp.sec*10**9+stamp.nsec<=0:
        raise ValueError(f'{kind}: native shape, stride or stamp invalid')
    return NS(width=width,height=height,step=step,data=data,encoding=enc,is_bigendian=int(sys.byteorder=='big'),header=NS(stamp=NS(sec=stamp.sec,nanosec=stamp.nsec)))


def subscribe(receive, fail):
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image
    n=Node(); callbacks=[]
    def cb(msg,kind):
        try: receive(kind,adapt(msg,kind))
        except Exception as e: fail(kind,str(e))
    for kind in ('rgb','depth'):
        fn=lambda msg,k=kind:cb(msg,k)
        callbacks.append(fn)
        if not n.subscribe(Image,'/aerial/'+kind,fn):
            raise RuntimeError('NATIVE_SUBSCRIBE_FAIL:'+kind)
    return n,callbacks
