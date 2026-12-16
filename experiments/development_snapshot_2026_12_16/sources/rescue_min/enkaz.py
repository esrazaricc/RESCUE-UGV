"""No world edits. Test-only position prior from the initial stationary robot."""
import json, math, subprocess, sys, time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

def pose(m):
    p=m.find('pose')
    if p is None: return [0.]*6
    if p.get('relative_to','') not in ('','world','__world__') or p.get('degrees')=='true':
        raise ValueError('Unsupported pose '+str(p.attrib))
    v=list(map(float,p.text.split()))
    if len(v)!=6 or not all(map(math.isfinite,v)): raise ValueError('pose')
    return v

def center(m,src):
    p=pose(m)
    link=m.find('link')
    vis=link.find('visual')
    mesh=vis.find('geometry/mesh')
    if mesh is None or any(pose(link)+pose(vis)): raise ValueError('mesh transform')
    uri=mesh.findtext('uri').removeprefix('file://')
    path=src.parent/uri
    scale=np.fromstring(mesh.findtext('scale','1 1 1'),sep=' ')
    with path.open(errors='replace') as f:
        pts=np.array([list(map(float,l.split()[1:4])) for l in f if l.startswith('v ')])*scale
    x,y,z,r,b,a=p
    c,s=math.cos,math.sin
    X,Y,Z=pts.T
    Y,Z=c(r)*Y-s(r)*Z,s(r)*Y+c(r)*Z
    X=c(b)*X+s(b)*Z
    X,Y=c(a)*X-s(a)*Y,s(a)*X+c(a)*Y
    return x+float(X.max()+X.min())/2,y+float(Y.max()+Y.min())/2

def convert(target,robot,live):
    x,y=target[0]-robot[0],target[1]-robot[1]
    a=live[2]-robot[5]
    return [live[0]+math.cos(a)*x-math.sin(a)*y,live[1]+math.sin(a)*x+math.cos(a)*y]

def live_pose():
    import rclpy
    from rclpy.time import Time
    from tf2_ros import Buffer,TransformListener,TransformException
    from go import yaw
    rclpy.init(args=[])
    node=rclpy.create_node('enkaz_initial_alignment')
    buf=Buffer(); listener=TransformListener(buf,node)
    until=time.monotonic()+35
    try:
        while time.monotonic()<until:
            rclpy.spin_once(node,timeout_sec=.1)
            try: t=buf.lookup_transform('map','rescue_ugv/chassis',Time()).transform
            except TransformException: continue
            return [t.translation.x,t.translation.y,yaw(t.rotation)]
        raise RuntimeError('NO_MAP_BASE')
    finally:
        node.destroy_node();rclpy.shutdown()

def main(src,d,mode):
    world=ET.parse(src).find('world')
    name=world.get('name')
    if mode=='prepare':
        (d/'clock.yaml').write_text(f"""- ros_topic_name: "/clock"
  gz_topic_name: "/world/{name}/clock"
  ros_type_name: "rosgraph_msgs/msg/Clock"
  gz_type_name: "gz.msgs.Clock"
  direction: GZ_TO_ROS
  qos_profile: CLOCK
  publisher_queue: 1
  lazy: false
""")
        print(name);return 0
    robot=pose(world.find("model[@name='rescue_ugv']"))
    targets=[]
    for m in world.findall('model'):
        label=m.get('name','')
        if not label.startswith('victim_'): continue
        try: t=center(m,src)
        except Exception as e:
            print('SKIP',label,str(e));continue
        targets.append((math.dist(robot[:2],t),label,t))
    if not targets: raise RuntimeError('NO_SDF_VICTIM_MESH')
    def test(label,t,move=False):
        live=live_pose()
        target=convert(t,robot,live)
        print('TARGET',label,'world',t,'robot_map',live,'target_map',target,flush=True)
        folder=d/('motion' if move else label)
        cmd=[sys.executable,'-u','go.py',*map(str,target),'--out',str(folder)]
        if move: cmd+=['--execute-sim']
        subprocess.run(cmd,check=False)
        return json.loads((folder/'result.json').read_text())
    results={}; candidates=[]
    for _,label,t in sorted(targets):
        row=test(label,t)
        results[label]=row
        if row['result']=='PLAN_OK': candidates.append((label,t))
        elif row['result'] not in ('NO_VALID_GOAL','RuntimeError ALREADY_NEAR_CHECK'): break
    (d/'result.json').write_text(json.dumps(results,indent=2))
    print('PLAN_RESULTS',{k:v['result'] for k,v in results.items()})
    if not candidates: return 1
    if mode=='--execute-sim' and all(v['result'] in ('PLAN_OK','NO_VALID_GOAL','RuntimeError ALREADY_NEAR_CHECK') for v in results.values()):
        label,t=candidates[0]
        if input('Gazebo: '+label+' icin hareketi baslatmak uzere GIT yaz > ').strip()=='GIT':
            result=test(label,t,True)
            results['motion']=result
            (d/'result.json').write_text(json.dumps(results,indent=2))
            return int(result['result']!='POSE_DEPTH_CONSISTENT')
    return 0
if __name__=='__main__': sys.exit(main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]))
