import json, math, time, argparse, warnings
from pathlib import Path
from collections import deque
import numpy as np
import cv2

N=640; HEIGHT=30.; FX=N/(2*math.tan(math.pi/6)); C=(N-1)/2; RES=.08; SIZE=375

def decode(msg,kind):
    enc=msg.encoding.lower()
    if kind=='thermal' and enc in ('mono16','16uc1'): dt='u2'; ch=1
    elif kind=='depth' and enc=='32fc1': dt='f4'; ch=1
    elif kind=='rgb' and enc in ('rgb8','bgr8'): dt='u1'; ch=3
    else: raise ValueError(f'{kind}: unsupported encoding {enc}')
    dtype=np.dtype(('>' if msg.is_bigendian else '<')+dt)
    assert (msg.height,msg.width)==(N,N) and msg.step>=N*ch*dtype.itemsize
    a=np.ndarray((N,N,ch),dtype=dtype,buffer=bytes(msg.data),strides=(msg.step,ch*dtype.itemsize,dtype.itemsize)).astype(np.dtype(dt),copy=True)
    if ch==1: return a[:,:,0]
    return cv2.cvtColor(a,cv2.COLOR_RGB2BGR) if enc=='rgb8' else a

def project(d):
    v,u=np.indices(d.shape,dtype=float)
    return -(v-C)*d/FX, -(u-C)*d/FX, HEIGHT-d

def analyze(thermal,depth,rgb,out):
    out.mkdir(parents=True,exist_ok=True)
    T=thermal.astype(np.float32)*.01
    valid=np.isfinite(depth)&(depth>.5)&(depth<45)
    d=np.where(valid,depth,np.nan)
    x,y,z=project(d)
    # Terrain preview: only visible near-floor returns mark a cell provisionally free.
    inside=valid&(x>=-15)&(x<15)&(y>=-15)&(y<15)
    rows,cols=np.where(inside); gx=np.floor((x[inside]+15)/RES).astype(int); gy=np.floor((y[inside]+15)/RES).astype(int)
    idx=gy*SIZE+gx; h=z[inside]
    ground=np.abs(h)<=.12; obstacle=h>.18
    grid=np.full(SIZE*SIZE,-1,np.int8); grid[idx[ground]]=0; grid[idx[obstacle]]=100
    mask=((T>=300)&(T<=318)).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    candidates=[]; marked=rgb.copy()
    for i in range(1,n):
        u,v,w,hh,area=map(int,stats[i]); pixels=labels==i; good=pixels&inside
        if area<12: continue
        count=int(good.sum()); c={'bbox':[u,v,u+w,v+hh],'area_px':area,'median_celsius':round(float(np.median(T[pixels])-273.15),2),'valid_depth_fraction':round(count/area,3),'person_confirmed':False,'world_xyz_estimate_m':None}
        if count>=12 and count/area>=.5:
            pp=np.column_stack((x[good],y[good],z[good])); spread=float(np.percentile(depth[good],90)-np.percentile(depth[good],10)); c['depth_spread_m']=round(spread,3)
            if spread<=.5:
                c['world_xyz_estimate_m']=np.round(np.median(pp,axis=0),3).tolist()
                c['status']='THERMAL_SURFACE_ESTIMATE_UNCALIBRATED'
            else: c['status']='DEPTH_SPREAD_TOO_HIGH'
        else: c['status']='INSUFFICIENT_DEPTH'
        candidates.append(c); cv2.rectangle(marked,(u,v),(u+w,v+hh),(0,0,255),2); cv2.putText(marked,str(len(candidates)),(u,max(15,v-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
    grid=grid.reshape(SIZE,SIZE)
    preview=np.full(grid.shape,127,np.uint8);preview[grid==0]=255;preview[grid==100]=0
    cv2.imwrite(str(out/'terrain_preview.png'),np.flipud(preview)); cv2.imwrite(str(out/'rgb.png'),rgb); cv2.imwrite(str(out/'rgb_candidates.png'),marked)
    heat=np.clip((T-290)/30*255,0,255).astype(np.uint8);cv2.imwrite(str(out/'thermal.png'),cv2.applyColorMap(heat,cv2.COLORMAP_INFERNO));cv2.imwrite(str(out/'warm_mask.png'),mask*255)
    np.savez_compressed(out/'sensor_data.npz',thermal_raw=thermal,depth_m=depth,terrain_preview=grid)
    result={'status':'SENSOR_CAPTURE_ONLY','coordinate_frame':'gazebo_world_estimate_NOT_nav2_map','calibration_verified':False,'map_for_navigation':False,'thermal_min_max_K':[float(T.min()),float(T.max())],'warm_pixels':int(mask.sum()),'valid_depth_fraction':round(float(valid.mean()),4),'ground_depth_median_m':round(float(np.median(depth[inside][ground])),3) if ground.any() else None,'grid':{'resolution_m':RES,'origin_xy':[-15,-15],'shape':[SIZE,SIZE],'free_preview':int((grid==0).sum()),'occupied_preview':int((grid==100).sum()),'unknown':int((grid==-1).sum())},'candidates':candidates}
    return result

def capture(out):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy.init(); node=Node('rescue_aerial_capture_only'); queues={k:deque(maxlen=8) for k in ('thermal','depth','rgb')}; subs=[]
    def receive(k,m): queues[k].append((m.header.stamp.sec*10**9+m.header.stamp.nanosec,m))
    for k in queues: subs.append(node.create_subscription(Image,'/aerial/'+k,lambda m,k=k:receive(k,m),qos_profile_sensor_data))
    samples=[]; last=-1; end=time.monotonic()+150
    try:
        while len(samples)<3 and time.monotonic()<end and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.2)
            if not all(queues.values()): continue
            for ts,tm in list(queues['thermal']):
                if ts<=last or ts<=0: continue
                ds,dm=min(queues['depth'],key=lambda a:abs(a[0]-ts));rs,rm=min(queues['rgb'],key=lambda a:abs(a[0]-ts))
                if max(abs(ds-ts),abs(rs-ts),abs(ds-rs))>20_000_000: continue
                frames=[decode(m,k) for m,k in [(tm,'thermal'),(dm,'depth'),(rm,'rgb')]]
                samples.append((ts,ds,rs,*frames));last=ts;print('AERIAL_SYNC_PASS',len(samples),ts,flush=True);break
        if len(samples)!=3: raise RuntimeError('3 eslesmis kare alinamadi: '+str({k:[s for s,_ in q] for k,q in queues.items()}))
        thermal=np.median([s[3] for s in samples],axis=0).astype(np.uint16)
        stack=np.stack([s[4] for s in samples]); stack[~(np.isfinite(stack)&(stack>.5)&(stack<45))]=np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning); depth=np.nanmedian(stack,axis=0)
        depth[np.isfinite(stack).sum(axis=0)<2]=np.nan
        result=analyze(thermal,depth,samples[1][5],out); result['frame_stamps_ns']=[list(s[:3]) for s in samples]
        (out/'aerial_report.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('AERIAL_REPORT:',json.dumps(result,allow_nan=False),flush=True)
    finally: node.destroy_node();rclpy.shutdown()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();capture(Path(a.out))
