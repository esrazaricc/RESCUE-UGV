import json,sys
from pathlib import Path
from alignment import alignment
from inventory import Inventory
import numpy as np
def process(d):
    inv=Inventory()
    last=0
    for r in json.loads((d/'rows.json').read_text()):
        if 'cameras' not in r:continue
        alignment(r)
        stamps=r['stamps_ns']
        if set(stamps)!={'rgb','thermal','depth'} or len(set(stamps.values()))!=1 or stamps['rgb']<=last or r['target_frame']!='world':raise ValueError('SYNC_OR_TF')
        last=stamps['rgb']
        k=r['cameras']['depth']
        with np.load(d/Path(r['file']).name,allow_pickle=False) as z:
            inv.feed(last,{key:z[key] for key in stamps},k['target_from_optical_translation_m'],k['target_from_optical_quaternion_xyzw'],k['intrinsics'])
    if not last:raise ValueError('NO_CALIBRATED_FRAME')
    data=inv.report()
    data['source']=sys.argv[2]
    (d/'inventory.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print('SOURCE',data['source'],'UNIQUE',data['unique_frames'],'CANDIDATES',len(data['queue']),'MOTION',False)
    for t in data['queue']:print(t['id'],t['xy'],'VIEWS',t['views'],'R95_M',round(t['radius95_max_m'],3))
if __name__=='__main__':process(Path(sys.argv[1]))
