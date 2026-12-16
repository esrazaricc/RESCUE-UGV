#!/usr/bin/env python3
"""Read-only live snapshot + offline registration and candidate projection.
Keep robot stationary. Never publishes TF, goals, or movement commands.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import io
import numpy as np
from scipy.spatial.transform import Rotation


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def stamp_ns(t):
    return int(t.sec)*10**9 + int(t.nanosec)


def map_snapshot():
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from nav_msgs.msg import OccupancyGrid
    from rosgraph_msgs.msg import Clock
    from tf2_ros import Buffer, TransformListener, TransformException
    rclpy.init()
    node = rclpy.create_node('registration_snapshot_reader')
    msgs = {}
    q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(OccupancyGrid, '/map', lambda m: msgs.update(map=m), q)
    qclock = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Clock, '/clock', lambda m: msgs.update(clock=m), qclock)
    buf = Buffer()
    listener = TransformListener(buf, node, spin_thread=False)
    try:
        deadline = time.monotonic()+35
        while time.monotonic()<deadline:
            rclpy.spin_once(node, timeout_sec=.2)
            if 'map' not in msgs or 'clock' not in msgs:
                continue
            try:
                tf = buf.lookup_transform('map','rescue_ugv/chassis',Time())
            except TransformException:
                continue
            m = msgs['map']; now = stamp_ns(msgs['clock'].clock)
            tf_stamp = stamp_ns(tf.header.stamp)
            if not now or not tf_stamp or abs(now-tf_stamp)>3*10**9:
                continue
            if m.header.frame_id != 'map':
                raise ValueError('Unexpected occupancy frame')
            p=m.info.origin.position; q=m.info.origin.orientation
            t=tf.transform.translation; r=tf.transform.rotation
            g=np.asarray(m.data,dtype=np.int8).reshape(m.info.height,m.info.width)
            origin=[p.x,p.y,p.z]; quat=[q.x,q.y,q.z,q.w]
            return dict(grid=g,resolution=float(m.info.resolution),origin_xyz=origin,
                        origin_quaternion=quat), dict(frame_id='map',stamp_ns=stamp_ns(m.header.stamp),
                        receipt_clock_ns=now,tf_stamp_ns=tf_stamp,
                        map_chassis_xyz=[t.x,t.y,t.z],map_chassis_quat=[r.x,r.y,r.z,r.w],
                        width=m.info.width,height=m.info.height,resolution_m=float(m.info.resolution),
                        origin_xyz=origin,origin_quaternion_xyzw=quat,
                        free_cells=int((g==0).sum()),occupied_cells=int((g==100).sum()),
                        unknown_cells=int((g==-1).sum()),registration_validated=False,motion_authorized=False)
        raise RuntimeError('MAP_TF_CLOCK_CAPTURE_FAILED')
    finally:
        node.destroy_node(); rclpy.try_shutdown()


def project(capture, report):
    def read(n):
        if capture.is_dir(): return (capture/n).read_bytes()
        with zipfile.ZipFile(capture) as z: return z.read('capture/'+n)
    a=json.loads(read('AERIAL_CANDIDATES_V1.json'))
    with np.load(io.BytesIO(read('SLAM_MAP.npz')),allow_pickle=False) as m:
        grid=m['grid'].copy(); res=float(m['resolution']); origin=m['origin_xyz'][:2].copy()
        rot=Rotation.from_quat(m['origin_quaternion']).as_matrix()[:2,:2]
    tr=report['world_from_map']; theta=math.radians(tr['yaw_deg']); c,s=math.cos(theta),math.sin(theta)
    R=np.array([[c,-s],[s,c]]); shift=np.array(tr['xy_m'])
    row=a['samples'][0]; out=[]
    for i,k in enumerate(row['candidates'],1):
        p=np.asarray(k['visible_surface_world_m'][:2],dtype=float)
        xy=R.T@(p-shift); cell=np.floor((rot.T@(xy-origin))/res).astype(int); x,y=map(int,cell)
        if not (0<=x<grid.shape[1] and 0<=y<grid.shape[0]): state='OUTSIDE_MAP'; value=None
        else:
            value=int(grid[y,x]); state={-1:'UNKNOWN',0:'FREE',100:'OCCUPIED'}.get(value,'OTHER_OCCUPANCY')
        out.append(dict(frame_local_id=f'A{i:02d}',world_xy_m=p.tolist(),candidate_map_xy_m=xy.tolist(),
                        map_cell_xy=[x,y],map_cell_value=value,map_cell_state=state,
                        thermal_depth_hypothesis=True,semantic_confirmed=False,motion_authorized=False))
    return dict(status='PROVISIONAL_ONLY' if report['status']=='GEOMETRY_CANDIDATE' else 'GEOMETRY_UNCERTAIN',
                geometry_status=report['status'],aerial_stamp_ns=row['stamps_ns']['depth'],candidates=out,
                registration_validated=False,localization_validated=False,motion_authorized=False,
                limitations=['one aerial frame; IDs are frame-local, not tracked targets',
                             'map cell state is not path safety or reachability',
                             'simulated camera calibration is used; no simulator robot pose input'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=Path.home()/'fusion_v3_dev')
    p.add_argument('--capture',type=Path,help='Offline ZIP/directory for projection-only test')
    p.add_argument('--geometry-report',type=Path,help='Existing report for offline projection-only test')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.capture:
        if not args.geometry_report: p.error('--geometry-report required for offline test')
        result=project(args.capture,json.loads(args.geometry_report.read_text()))
        save_json(args.out,result); print(json.dumps(result,indent=2)); return
    base=args.base.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    capture=out/'capture'
    before,bmeta=map_snapshot()
    save_json(out/'MAP_BEFORE.json',bmeta)
    # The collector creates its output directory itself. Do not enable legacy stationary anchor.
    subprocess.run([sys.executable,'-u',str(base/'aerial_candidates_v2.py'),'--frames','5','--timeout','120','--outdir',str(capture)],cwd=base,check=True)
    after,ameta=map_snapshot()
    save_json(out/'MAP_AFTER.json',ameta)
    a=json.loads((capture/'AERIAL_CANDIDATES_V1.json').read_text())
    stamps=[r['stamps_ns']['depth'] for r in a['samples']]
    pos=float(np.linalg.norm(np.asarray(bmeta['map_chassis_xyz'])-np.asarray(ameta['map_chassis_xyz'])))
    angle=float((Rotation.from_quat(bmeta['map_chassis_quat']).inv()*Rotation.from_quat(ameta['map_chassis_quat'])).magnitude())
    same=all(np.array_equal(before[k],after[k]) for k in before)
    bracket=bool(stamps and bmeta['receipt_clock_ns']<=min(stamps)<=max(stamps)<=ameta['receipt_clock_ns'])
    check=dict(map_unchanged=same,pose_endpoint_delta_m=pos,pose_endpoint_delta_deg=math.degrees(angle),
               clock_brackets_aerial=bracket,aerial_frames=len(stamps),map_stamp_before_ns=bmeta['stamp_ns'],
               map_stamp_after_ns=ameta['stamp_ns'],registration_validated=False,motion_authorized=False)
    save_json(out/'SNAPSHOT_CHECK.json',check); print('SNAPSHOT_CHECK',json.dumps(check),flush=True)
    np.savez_compressed(capture/'SLAM_MAP.npz',**after); save_json(capture/'MAP_REPORT.json',ameta)
    if not (same and pos<=.02 and angle<=math.radians(1) and bracket and a['status']=='AERIAL_CANDIDATES_COMPLETE' and len(stamps)==5):
        raise RuntimeError('SNAPSHOT_UNCERTAIN: preserved capture; no registration candidate produced')
    reg=out/'REGISTRATION_GEOMETRY_V1_REPORT.json'
    subprocess.run([sys.executable,'-u',str(base/'registration_geometry_v1.py'),'--capture',str(capture),'--out',str(reg)],cwd=base,check=True)
    result=project(capture,json.loads(reg.read_text()))
    save_json(out/'AERIAL_MAP_PREVIEW.json',result); print('AERIAL_MAP_PREVIEW',json.dumps(result,indent=2),flush=True)
    print('SNAPSHOT_COMPLETE',out)

if __name__=='__main__': main()
