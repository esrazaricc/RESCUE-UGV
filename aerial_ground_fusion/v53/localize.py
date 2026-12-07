"""Read-only overhead robot localization and route feasibility, no motor or TF publishing."""
import math, json, time, argparse, re, subprocess, hashlib, heapq
from collections import deque
from pathlib import Path
import os as _os
import numpy as np
import cv2
from camera_decode import decode, FX, C
BASE=Path(__file__).resolve().parent
SPAWN=np.array([-12.77,-1.19]); RES=.08

def angle(a): return math.atan2(math.sin(a),math.cos(a))
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def stamp(m): return m.header.stamp.sec*10**9+m.header.stamp.nanosec

def detect(rgb,d):
    if rgb.shape!=(640,640,3) or d.shape!=(640,640):raise ValueError('IMAGE_SHAPE')
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV),(5,110,100),(30,255,255))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    matches=[]
    for i in range(1,n):
        u,v,w,h,area=map(int,stats[i]); m=(labels==i)&np.isfinite(d)&(d>29.5)&(d<29.85)
        if not 45<=area<=200 or m.sum()<.70*area:continue
        vv,uu=np.where(m);dd=d[m].astype(float);pts=np.column_stack((-(vv-C)*dd/FX,-(uu-C)*dd/FX));center=np.median(pts,axis=0)
        eig,vec=np.linalg.eigh(np.cov(pts.T));ratio=float(eig[1]/max(eig[0],1e-9));axis=vec[:,1]; span=np.ptp(pts@vec,axis=0)
        if not (.20<=span[0]<=.65 and .38<=span[1]<=.90 and ratio>=1.3):continue
        matches.append({'xy':center.tolist(),'axis_yaw_rad':angle(math.atan2(axis[1],axis[0])),'axis_ratio':ratio,'span_m':span.tolist(),'area_px':area,'depth_valid_px':int(m.sum()),'height_median_m':float(np.median(30-dd)),'bbox':[u,v,u+w,v+h]})
    if len(matches)!=1: raise ValueError('ROBOT_DETECTION_AMBIGUOUS:'+str(matches))
    return matches[0]

def check_camera():
    # Only the camera rig pose is checked, never a victim or robot pose.
    t=subprocess.run(['gz','model','-m','aerial_recon','-p'],capture_output=True,text=True,timeout=20,check=True).stdout
    m=re.search(r'Pose\s*\[ XYZ \(m\) \]\s*\[ RPY \(rad\) \]:\s*\[([^\]]+)\]\s*\[([^\]]+)\]',t)
    if not m:raise RuntimeError('CAMERA_POSE_PARSE_FAIL')
    v=np.array([float(a) for s in m.groups() for a in s.split()]);r,p,y=v[3:];cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    R=np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
    if not np.allclose(v[:3],[0,0,30],atol=.015,rtol=0) or not np.allclose(R,[[0,0,1],[0,1,0],[-1,0,0]],atol=.015,rtol=0):raise RuntimeError('CAMERA_POSE_FAIL:'+str(v))
    return v.tolist()

def route_preview(xy):
    with np.load(BASE/'global_grid.npz',allow_pickle=False) as a:g=a['grid'];clear=a['clearance']
    report=json.loads((BASE/'global_report.json').read_text());c=min((c for c in report['candidates'] if c.get('path_world_xy')),key=lambda c:c['endpoint_target_distance_m']);
    def cell(p):return tuple(np.floor((np.array(p)[::-1]+15)/RES).astype(int))
    def point(c):return ((np.array(c)[::-1]+.5)*RES-15).tolist()
    def valid(c):return all(0<=v<375 for v in c) and g[c]==0 and clear[c]>=1.11
    start=cell(xy);end=cell(c['endpoint_xy']);result={'candidate_id':c['id'],'stage_endpoint':c['endpoint_xy'],'observation_verified':False,'minimum_clearance_required_m':1.11,'start_cell_clearance_m':float(clear[start]) if all(0<=i<375 for i in start) else None,'path_world_xy':None}
    if not valid(start) or not valid(end) or clear[end]<1.27:return dict(result,status='NO_SAFE_START_OR_ENDPOINT')
    q=[(math.dist(start,end),0.,start)];cost={start:0.};parent={}
    while q:
        _,d,u=heapq.heappop(q)
        if d>cost[u]+1e-9:continue
        if u==end:
            path=[u]
            while path[-1]!=start:path.append(parent[path[-1]])
            path=path[::-1];return dict(result,status='STAGE_ROUTE_PREVIEW_ONLY',path_world_xy=[point(i) for i in path],path_length_m=round(d*RES,3),minimum_cell_clearance_m=float(min(clear[i] for i in path)))
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            v=(u[0]+dy,u[1]+dx)
            if not valid(v) or (dy and dx and not(valid((u[0]+dy,u[1])) and valid((u[0],u[1]+dx)))):continue
            nd=d+math.hypot(dy,dx)
            if nd<cost.get(v,float('inf')):cost[v]=nd;parent[v]=u;heapq.heappush(q,(nd+math.dist(v,end),nd,v))
    return dict(result,status='NO_SAFE_ROUTE')

def main(out):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer,TransformListener
    world=Path(_os.environ.get('RESCUE_ROOT', str(BASE.parent.parent)))/'sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf'
    if hashlib.sha256(world.read_bytes()).hexdigest()!=json.loads((BASE/'physics_manifest.json').read_text())['new_world_sha256']:raise RuntimeError('WORLD_HASH_MISMATCH')
    pose=check_camera(); print('CAMERA_POSE_PASS',pose,flush=True)
    rclpy.init();node=Node('rescue_aerial_pose_audit');buf=Buffer();listener=TransformListener(buf,node);queues={k:deque(maxlen=100 if k=='odom' else 8) for k in ('rgb','depth','odom')};subs=[]
    def receive(k,m):queues[k].append((stamp(m),time.monotonic(),m))
    for k in ('rgb','depth'):subs.append(node.create_subscription(Image,'/aerial/'+k,lambda m,k=k:receive(k,m),qos_profile_sensor_data))
    subs.append(node.create_subscription(Odometry,'/model/rescue_ugv/odometry',lambda m:receive('odom',m),qos_profile_sensor_data))
    rows=[];last=-1;deadline=time.monotonic()+100;last_rgb=None
    try:
        while len(rows)<5 and time.monotonic()<deadline and rclpy.ok():
            rclpy.spin_once(node,timeout_sec=.15)
            if not all(queues.values()):continue
            for ts,rt,rm in list(queues['rgb']):
                if ts<=last or ts<=0 or time.monotonic()-rt>4:continue
                ds,dt,dm=min(queues['depth'],key=lambda a:abs(a[0]-ts));os,ot,om=min(queues['odom'],key=lambda a:abs(a[0]-ts));
                if abs(ds-ts)>20_000_000 or max(abs(os-ts),abs(os-ds))>70_000_000 or time.monotonic()-ot>4:continue
                if om.header.frame_id!='rescue_ugv/odom' or om.child_frame_id!='rescue_ugv/chassis':raise RuntimeError('ODOM_FRAME_MISMATCH:'+str([om.header.frame_id,om.child_frame_id]))
                twist=om.twist.twist
                if math.hypot(twist.linear.x,twist.linear.y)>.02 or abs(twist.angular.z)>.03:raise RuntimeError('ROBOT_NOT_STATIONARY')
                try: tf=buf.lookup_transform('map','rescue_ugv/odom',Time(nanoseconds=os)).transform
                except Exception:continue
                last=ts;rgb=decode(rm,'rgb');depth=decode(dm,'depth');det=detect(rgb,depth);op=om.pose.pose; oxy=np.array([op.position.x,op.position.y]); oy=yaw(op.orientation); ty=yaw(tf.rotation);R=np.array([[math.cos(ty),-math.sin(ty)],[math.sin(ty),math.cos(ty)]]);mxy=np.array([tf.translation.x,tf.translation.y])+R@oxy
                row=dict(det,stamp_ns=ts,rgb_depth_skew_ms=abs(ds-ts)/1e6,odom_skew_ms=abs(os-ts)/1e6,odom_xy=oxy.tolist(),odom_yaw_rad=oy,map_xy=mxy.tolist(),map_yaw_rad=angle(ty+oy),map_to_odom_xy=[tf.translation.x,tf.translation.y],map_to_odom_yaw_rad=ty,naive_world_xy=(SPAWN+oxy).tolist(),naive_world_error_m=float(np.linalg.norm(SPAWN+oxy-np.array(det['xy']))))
                rows.append(row);last_rgb=rgb;np.savez_compressed(out/f'frame_{len(rows)}.npz',rgb_bgr=rgb,depth_m=depth);print('AERIAL_POSE_SAMPLE',json.dumps(row),flush=True);break
        if len(rows)!=5:raise RuntimeError('5_SYNCED_POSE_SAMPLES_REQUIRED')
        check_camera();pts=np.array([a['xy'] for a in rows]);center=np.median(pts,axis=0);spread=float(np.max(np.linalg.norm(pts-center,axis=1)));axes=np.array([a['axis_yaw_rad'] for a in rows]);a=.5*math.atan2(float(np.mean(np.sin(2*axes))),float(np.mean(np.cos(2*axes))));angular_spread=float(max(abs(.5*angle(2*(v-a))) for v in axes));
        if spread>.12 or angular_spread>.20:raise RuntimeError('AERIAL_POSE_NOT_REPEATABLE')
        p=route_preview(center);res={'status':'AERIAL_POSITION_REPEATABLE','camera_pose':pose,'samples':rows,'aerial_xy':center.tolist(),'stationary_position_spread_m':spread,'axis_yaw_candidates_rad':[a,angle(a+math.pi)],'axis_spread_rad':angular_spread,'heading_resolved':False,'naive_odom_error_median_m':float(np.median([r['naive_world_error_m'] for r in rows])),'route_preview':p,'motion_sent':False,'robot_or_victim_ground_truth_used':False}
        (out/'pose_report.json').write_text(json.dumps(res,indent=2,allow_nan=False));b=rows[-1]['bbox'];cv2.rectangle(last_rgb,tuple(b[:2]),tuple(b[2:]),(0,0,255),2);cv2.imwrite(str(out/'robot_detection.png'),last_rgb);print('AERIAL_POSITION_PASS',json.dumps({k:v for k,v in res.items() if k not in ('samples','route_preview')}),flush=True);print('ROUTE_PREVIEW',json.dumps({k:v for k,v in p.items() if k!='path_world_xy'}),flush=True)
    finally:node.destroy_node();rclpy.shutdown()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);main(out)
