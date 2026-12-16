"""Run with Arzu's runtime environment. No ROS, no command publisher."""
import sys,json
from pathlib import Path
import numpy as np

def replay(runtime,folder,serialize):
    odom=sorted(json.loads((folder/'v6_odom.json').read_text()),key=lambda x:x[0])
    frames=sorted(folder.glob('v6_*.npz'))
    if not frames or not odom:raise ValueError('No paired samples')
    j=0
    with (folder/'v6_output.jsonl').open('w') as f:
        for path in frames:
            with np.load(path,allow_pickle=False) as a:
                ts=int(a['stamp_ns'])
                while j<len(odom) and (j==0 or odom[j-1][0]<ts):
                    runtime.add_odometry(*odom[j]);j+=1
                out=runtime.step(ts,rgb=a['rgb'],thermal=a['thermal'],depth=a['depth'],sensor_stamps_ns=dict.fromkeys(['rgb','depth','thermal'],ts))
                print(serialize(out),file=f)
                print(folder.name,ts,[x.get('approach',{}).get('status') for x in out['targets']])

if __name__=='__main__':
    pkg=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(pkg))
    from victim_tracker import TrackedGroundRuntime
    from perception_runtime import to_json
    for p in sorted(Path(sys.argv[2]).glob('victim_*/v6_odom.json')):
        replay(TrackedGroundRuntime(pkg/'tracking_config.json'),p.parent,to_json)
