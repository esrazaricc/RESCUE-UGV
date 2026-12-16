from pathlib import Path
import json,sys,hashlib
import numpy as np
from inventory import Inventory
from alignment import alignment
out=Path(sys.argv[1])
r=json.loads((out/'rows.json').read_text())[0]
alignment(r)
s=r['stamps_ns']
if len(set(s.values()))!=1 or r['target_frame']!='world':raise ValueError('invalid reference')
k=r['cameras']['depth']
inv=Inventory()
with np.load(out/'air_00.npz') as z:
    inv.feed(s['rgb'],{key:z[key] for key in s},k['target_from_optical_translation_m'],k['target_from_optical_quaternion_xyzw'],k['intrinsics'])
data=inv.report()
(out/'v62_replay.json').write_text(json.dumps(data,indent=2,allow_nan=False))
print('V62 AIR',[(t['id'],t['xy']) for t in data['queue']])
