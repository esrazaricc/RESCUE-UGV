"""Lossless sensor transport and candidate evidence, not calibrated localization."""
import base64,hashlib,zlib
import numpy as np
SHAPES={'rgb':(240,320,3),'depth':(240,320),'thermal':(240,320)}
DTYPES={'rgb':np.dtype('u1'),'depth':np.dtype('<f4'),'thermal':np.dtype('<u2')}
MAX_SKEW_NS=20_000_000

def digest(data):return hashlib.sha256(data).hexdigest()
def pack(k,a):
    a=np.ascontiguousarray(a,dtype=DTYPES[k])
    if a.shape!=SHAPES[k]:raise ValueError('bad shape '+k)
    raw=a.tobytes();return {'sha256':digest(raw),'data':base64.b64encode(zlib.compress(raw,1)).decode('ascii')}
def unpack(k,p):
    n=int(np.prod(SHAPES[k]))*DTYPES[k].itemsize
    if len(p['data'])>2*n+2048:raise ValueError('oversize payload')
    b=base64.b64decode(p['data'],validate=True);d=zlib.decompressobj();raw=d.decompress(b,n+1)
    if len(raw)!=n or not d.eof or d.unused_data or d.unconsumed_tail or digest(raw)!=p['sha256']:raise ValueError('invalid payload '+k)
    return np.frombuffer(raw,dtype=DTYPES[k]).reshape(SHAPES[k])
def sync(stamps):
    if set(stamps)!=set(SHAPES) or any(type(v)!=int or v<=0 for v in stamps.values()):raise ValueError('invalid stamps')
    span=max(stamps.values())-min(stamps.values())
    if span>MAX_SKEW_NS:raise ValueError('sensor skew')
    return span/1e6

def evidence(depth,thermal,boxes):
    if depth.shape!=SHAPES['depth'] or thermal.shape!=SHAPES['thermal']:raise ValueError('bad sensor shapes')
    kelvin=thermal.astype(np.float32)*.01;warm=(kelvin>=300)&(kelvin<=318)
    out={'status':'NO_RGB_CANDIDATE','temperature_range_k':[float(kelvin.min()),float(kelvin.max())],'warm_pixels':int(warm.sum()),'registration_validated':False,'motion_authorized':False,'candidates':[]}
    if not boxes:return out
    out['status']='NO_RGB_THERMAL_DEPTH_SUPPORT'
    for b in boxes:
        x0,y0,x1,y1=b['xyxy'];x0,y0=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)));x1,y1=min(320,int(np.ceil(x1))),min(240,int(np.ceil(y1)))
        if x1<=x0 or y1<=y0:continue
        region=warm[y0:y1,x0:x1];dd=depth[y0:y1,x0:x1];n=int(region.sum());valid=region & np.isfinite(dd)&(dd>.1)&(dd<30);nv=int(valid.sum())
        rec={'bbox':b['xyxy'],'confidence':b['confidence'],'warm_pixels_in_box':n,'warm_box_fraction':n/region.size,'warm_capture_fraction':n/max(1,int(warm.sum())),'valid_warm_depth_fraction':nv/max(1,n),'status':'NO_WARM_SUPPORT'};out['candidates'].append(rec)
        # Conservative candidate checks; thresholds not tuned on this live run.
        if n<12 or n/region.size<.03:continue
        rec['status']='INSUFFICIENT_DEPTH'
        if nv<12 or nv/n<.5:continue
        vals=dd[valid];spread=float(np.percentile(vals,90)-np.percentile(vals,10));rec.update(depth_median_m=float(np.median(vals)),depth_spread_m=spread,status='DEPTH_SPREAD_REJECT')
        if spread>.5:continue
        rec['status']='RGB_THERMAL_DEPTH_CANDIDATE';out['status']=rec['status']
    return out
