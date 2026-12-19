"""Offline simulated per-stop association only. No ROS. Never export a validated world transform."""
from pathlib import Path
import sys,zipfile,json,io,math,hashlib
import check
base=Path(__file__).resolve().parent
sys.path.append(str(base.parent/'R59'/'offline'))
from replay import replay,q,np

def evaluate(src):
    gate=check.check(src)
    output=dict(consistency=gate,registration_validated=False,motion_authorized=False,scope='SIMULATION_REPLAY_ONLY',status='HOLD')
    if not gate['simulation_consistency']:return output
    with zipfile.ZipFile(src) as z:
        d=json.loads(z.read('localization.json'))
        end=d['final_odometry']
        if not (end['consecutive']>=5 and 0<=end['speed']<.02 and 0<=end['turn']<.03 and d['remaining_m']<.15):return output
        lp=replay(io.BytesIO(z.read('views.zip')))
        # Only allow local map associations in this isolated offline tracker.
        lp.set_map_validation(gate['simulation_consistency'],'R62_SIM_CONSISTENCY_ONLY')
        seen=[]
        for r in d['frames']:
            t=r['stamp_ns'];x,y,h=r['map_pose'];u,v,b=r['odom_pose'];a=h-b
            if not lp.add_odometry(t,'rescue_ugv/odom','rescue_ugv/chassis',[u,v,0],q(b))[0]:raise ValueError('odom')
            if not lp.add_transform(t,'map','rescue_ugv/odom',[x-u*math.cos(a)+v*math.sin(a),y-u*math.sin(a)-v*math.cos(a),0],q(a))[0]:raise ValueError('tf')
            with np.load(io.BytesIO(z.read(r['file'])),allow_pickle=False) as f:arr=dict(f)
            if set(arr)!={'rgb','thermal','depth'} or any(hashlib.sha256(w.tobytes()).hexdigest()!=r['sha256'][k] for k,w in arr.items()):raise ValueError('frame')
            env=lp.process_ground(t,**arr,sensor_stamps_ns=dict.fromkeys(arr,t),now_ns=t)
            if env['warnings']:raise ValueError(env['warnings'])
            if env['frame_check']['independent']:
                for obj in lp.last_ground_out['targets']:
                    if obj['observed_this_frame']:seen.append((t,obj['target_id']))
        v=lp.verify_arrival(d['target'],end['t'])
        ts=sorted({s for s,i in seen if i in v['ground_track_ids'] and 0<=end['t']-s<=2e9})
        output.update(arrival=v,window_stamps_ns=ts)
        if len(ts)>=2 and v['status']=='SAME_VICTIM_VERIFIED':
            output.update(status='SIM_ONLY_TARGET_MATCH',margin_ms=(ts[-2]+2000000000-end['t'])/1e6)
    return output

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use standard Python')
    obj=evaluate(sys.argv[1]);print(obj['status'],obj.get('margin_ms'))
    Path(Path(sys.argv[1]).stem+'_evaluation.json').write_text(json.dumps(obj,indent=2,allow_nan=False))
