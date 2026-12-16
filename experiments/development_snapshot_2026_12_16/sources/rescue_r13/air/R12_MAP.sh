#!/bin/bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest="$HOME"
d=$(mktemp -d "$HOME/R12_MAP_XXXXXXXX")
archive(){
  /usr/bin/python3 -m zipfile -c "$dest/${d##*/}.zip" "$d" && echo "KANIT $dest/${d##*/}.zip"
}
trap archive EXIT
(
echo "R12 READ ONLY motion_authorized=False"
free -h
state=$(cat "$HOME/R111_STATE_DIR.txt")
test "$state" = "$HOME/.rescue_nav_r111.iXAoE6"
if [ -e "$state/stop_interlock.json" ]; then echo HOLD_STOP; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
sha256sum -c <<'SUM'
f0d0f676e7f86e2487a9d4a83eba5b048bc691c64f20d5dbc657d673294acf4d  read954.py
df73a9df0926ffd7a5663d9c1780123ad0e8cdd6acac7b205f46efdd8dd93b95  fit.py
4e0f2e4ea3bf06143c3cca361695e91f77eb587369bb50137d1d8fce2e11cd5a  registration_geometry_v1.py
SUM
/usr/bin/python3 -Bu read954.py "$d"
/usr/bin/python3 -Bu fit.py "$d"
cd "$here"
(cd v62 && sha256sum -c SHA256SUMS.txt --quiet)
echo '0fba328d24605e9dc0b6d2ac3d01fd486b0356427f3c4d29b149827f5accb5d1  v62/replay96.py' | sha256sum -c -
for py in "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/fusion_v3_dev/.venv/bin/python" "$HOME/rescue_multi65/env/bin/python" "$HOME/rescue_ugv/.venv/bin/python" python3; do
  if "$py" -c 'import numpy,onnxruntime,PIL' 2>/dev/null; then
    "$py" -Bu v62/replay96.py "$d"
    break
  fi
done
test -s "$d/v62_replay.json" || { echo NO_ONNX_RESULT; exit 3; }
/usr/bin/python3 - "$d" <<'PY'
import json,sys,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
d=Path(sys.argv[1])
def read(n):return json.loads((d/(n+'.json')).read_text())
reg=read('registration')
track=read('v62_replay')
m=read('streams')['map']
print('REG',reg['status'],'MAP_DELTA_MS',m['map_delta_ms'])
if reg['status']!='GEOMETRY_CANDIDATE':sys.exit('HOLD_GEOMETRY')
stamp=reg['aerial_stamp_ns']
if track['frame']!='world' or stamp!=m['tf_stamp_ns'] or abs(stamp-m['stamp_ns'])>5e9:sys.exit('HOLD_SYNC')
tf=reg['world_from_map']
rot=Rotation.from_euler('z',tf['yaw_deg'],degrees=True).as_matrix()[:2,:2]
pose=np.array(m['map_chassis_xyz'][:2])
with np.load(d/'SLAM_MAP.npz') as z:
    grid=z['grid']
    orig=z['origin_xyz'][:2]
    axes=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2]
    res=float(z['resolution'])
def cell(xy):
    x,y=np.floor(axes.T@(xy-orig)/res).astype(int)
    if not(0<=y<grid.shape[0] and 0<=x<grid.shape[1]):return 'OUTSIDE'
    v=int(grid[y,x])
    return 'UNKNOWN' if v<0 else 'FREE' if v==0 else 'OCCUPIED' if v==100 else 'INTERMEDIATE'
rows=[]
print('ROBOT',pose,'GRID',grid.shape,'RES',res)
for a in track['queue']:
    if not a['samples'] or any(s['stamp_ns']!=stamp for s in a['samples']):sys.exit('HOLD_TIME')
    xy=rot.T@(np.array(a['xy'])-tf['xy_m'])
    rec=dict(id=a['id'],world=a['xy'],map_hint=xy.round(3).tolist(),cell=cell(xy),
             straight_m=round(math.dist(xy,pose),3),radius_m=a['radius95_max_m'])
    rows.append(rec)
    print(rec)
report=dict(candidates=rows,registration_validated=False,motion_authorized=False,approach_order=None)
(d/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print('REVIEW_ONLY',len(rows),'HOLD_UNVALIDATED_TRANSFORM')
PY
) 2>&1 | tee "$d/log.txt"
