"""Passive native Gazebo sensor capture; never publishes or changes the world."""
import argparse, collections, hashlib, json, math, threading, time
from pathlib import Path
import numpy as np
from PIL import Image

TOPICS={'rgb':'/rescue_ugv/camera','depth':'/rescue_ugv/depth','thermal':'/rescue_ugv/thermal','lidar':'/rescue_ugv/scan','odom':'/model/rescue_ugv/odometry','aerial':'/aerial/rgb'}
TOL={'depth':20_000_000,'thermal':20_000_000,'lidar':120_000_000,'odom':60_000_000}

def decode_image(k,m):
    fmt=m.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[m.pixel_format_type].name
    dt,n,allowed={'rgb':('u1',3,('RGB_INT8','BGR_INT8')),'aerial':('u1',3,('RGB_INT8','BGR_INT8')),'depth':('<f4',1,('R_FLOAT32',)),'thermal':('<u2',1,('L_INT16','L16'))}[k]
    dt=np.dtype(dt);w,h=int(m.width),int(m.height);width=w*n*dt.itemsize
    if fmt not in allowed or not (0<w<=4096 and 0<h<=4096) or m.step<width or len(m.data)!=h*m.step:raise ValueError(f'{k} invalid image format/shape {fmt} {w}x{h}')
    a=np.frombuffer(m.data,np.uint8).reshape(h,m.step)[:,:width].copy().view(dt).reshape(h,w,n)
    return (a[:,:,::-1].copy() if fmt=='BGR_INT8' else a) if n==3 else a[:,:,0]

def decode_scan(m):
    r=np.asarray(m.ranges,dtype=np.float32);meta=dict(angle_min=float(m.angle_min),angle_increment=float(m.angle_step),range_min=float(m.range_min),range_max=float(m.range_max))
    if r.ndim!=1 or len(r) not in (360,1440) or not np.isfinite(list(meta.values())).all() or meta['angle_increment']<=0 or not 0<=meta['range_min']<meta['range_max']:raise ValueError('invalid lidar metadata')
    return dict(ranges=r,**meta)

def decode_odom(m):
    p=m.pose.position;q=m.pose.orientation;t=m.twist
    y=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    o=[p.x,p.y,y,t.linear.x,t.angular.z]
    if not np.isfinite(o).all():raise ValueError('invalid odometry')
    return o

def pick(buffers,last,now):
    # Aerial at 1 Hz is causal, may be reused, and its age is explicit.
    good={k:[r for r in buffers[k] if 0<=now-r[1]<=5 and (k=='aerial' or r[0]>last.get(k,-1))] for k in TOPICS}
    for rgb in reversed(good['rgb']):
        g={'rgb':rgb}
        for k,tol in TOL.items():
            opts=[r for r in good[k] if abs(r[0]-rgb[0])<=tol]
            if not opts:break
            g[k]=min(opts,key=lambda r:abs(r[0]-rgb[0]))
        if len(g)!=5:continue
        if max(g[k][0] for k in ('rgb','depth','thermal'))-min(g[k][0] for k in ('rgb','depth','thermal'))>20_000_000:continue
        aa=[r for r in good['aerial'] if 0<=rgb[0]-r[0]<=1_500_000_000]
        if aa:g['aerial']=max(aa,key=lambda r:r[0])
        return g
    return None

def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def summarize(rows):
    unique={k:len({r['hashes'][k] for r in rows if k in r['hashes']}) for k in ('rgb','depth','thermal','lidar','aerial')}
    poses=[r['odom'] for r in rows];p0=poses[0] if poses else [0,0,0,0,0]
    d=max((math.hypot(p[0]-p0[0],p[1]-p0[1]) for p in poses),default=0)
    a=max((abs(math.atan2(math.sin(p[2]-p0[2]),math.cos(p[2]-p0[2]))) for p in poses),default=0)
    return dict(unique_array_hashes=unique,complete_six_streams=sum('aerial' in r['stamps_ns'] for r in rows),max_odom_displacement_m=d,max_odom_yaw_change_deg=math.degrees(a),pose_diversity_observed=bool(d>=.1 or a>=math.radians(10)))

