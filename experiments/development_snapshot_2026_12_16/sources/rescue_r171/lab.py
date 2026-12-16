from window import complete
import json,sys,time,subprocess,signal,os,uuid
from pathlib import Path
import numpy as np
from decode import pixels
from collections import defaultdict
def run(d):
    import rclpy
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    names=list(json.loads((d/'look.json').read_text())['views'])
    keys=['rgb','depth','thermal']
    topics={f'/r17/{n}/{k}':(n,k) for n in names for k in keys}
    children=[]
    def launch(cmd,log):
        with (d/log).open('w') as f:
            children.append(subprocess.Popen(cmd,start_new_session=True,stdout=f,stderr=subprocess.STDOUT))
    rclpy.init()
    node=rclpy.create_node('r17_read')
    frames={n:defaultdict(dict) for n in names}
    stamps={n:[] for n in names}
    def got(msg,n,k):
        if complete(stamps[n]):return
        t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if t<600000000 or stamps[n] and t<=stamps[n][-1]:return
        b=frames[n]
        b[t][k]=pixels(msg,k)
        if len(b[t])==3:
            np.savez_compressed(d/f'{n}_{t}.npz',**b.pop(t))
            stamps[n].append(t)
        while len(b)>12:b.pop(min(b))
    try:
        for topic,(n,k) in topics.items():
            node.create_subscription(Image,topic,lambda msg,n=n,k=k:got(msg,n,k),qos_profile_sensor_data)
        launch(['gz','sim','-s','-r',str(d/'lab.sdf')],'gazebo.log')
        launch(['ros2','run','ros_gz_bridge','parameter_bridge',*[t+'@sensor_msgs/msg/Image[gz.msgs.Image' for t in topics]],'bridge.log')
        start=time.monotonic();nextlog=start+10
        while rclpy.ok() and not all(map(complete,stamps.values())):
            if any(p.poll()!=None for p in children):raise RuntimeError('LAB_EXIT')
            if time.monotonic()-start>115:break
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()>nextlog:
                print('SYNC',{k:len(v) for k,v in stamps.items()},flush=True);nextlog+=10
    finally:
        (d/'stamps.json').write_text(json.dumps(stamps))
        for p in children:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGINT)
                except ProcessLookupError:pass
        for p in children:
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
        node.destroy_node();rclpy.try_shutdown()
    if not any(stamps.values()):raise RuntimeError('NO_SYNC')
if __name__=='__main__':run(Path(sys.argv[1]))
