import sys,json,math
from pathlib import Path
import numpy as np
from modelpath import runtime
def compare(net):
    rows={}
    for n,deg in [('side',80),('zoom',40)]:
        with np.load('replay/'+n+'.npz',allow_pickle=False) as f:
            a={k:f[k] for k in ['rgb','thermal','depth']}
        if deg==40:
            for profile in net.profile_cfg.values():
                profile['ground']['depth']['hfov_rad']=math.radians(deg)
        t=600000000
        info=net.infer(source='ground',stamp_ns=t,sensor_stamps_ns=dict.fromkeys(a,t),**a)
        rows[n]=dict(hfov_deg=deg,experimental=deg==40,result=info)
        print('REPLAY',n,'RGB',len(info['candidates']),'THERMAL_DEPTH',info['thermal_hypothesis_count'],'RGB_T_D',sum(bool(c['rgb_support'] and c['thermal_support'] and c['depth_valid']) for c in info['candidates']))
    return dict(views=rows,distinct_positions=1,motion_authorized=False,confirmed_people=0)
if __name__=='__main__':
    result=compare(runtime())
    (Path(sys.argv[1])/'replay.json').write_text(json.dumps(result,indent=2,allow_nan=False))
