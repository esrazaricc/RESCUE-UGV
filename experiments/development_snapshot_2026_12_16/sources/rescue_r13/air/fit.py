import json,sys
from pathlib import Path
import registration_geometry_v1 as geo
out=Path(sys.argv[1])
rows=json.loads((out/'rows.json').read_text())
if not rows:raise SystemExit('NO_SYNC_MAP_POSE_CAMERA')
(out/'AERIAL_CANDIDATES_V1.json').write_text(json.dumps(dict(samples=rows)))
try:reg=geo.run(out)
except Exception as e:reg=dict(status='GEOMETRY_UNCERTAIN',error=repr(e))
(out/'registration.json').write_text(json.dumps(reg,indent=2,allow_nan=False))
print(reg['status'],'median_m',reg.get('median_nn_error_m'),'p90_m',reg.get('p90_nn_error_m'))
