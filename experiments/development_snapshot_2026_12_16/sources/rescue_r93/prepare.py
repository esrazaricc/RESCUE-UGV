from pathlib import Path
import numpy as np,json,sys,io,zipfile
z=zipfile.ZipFile(sys.argv[1])
mf=next(k for k in z.namelist() if k.endswith('/verified_manifest.jsonl'))
prefix=mf.split('/')[0]+'/'
src={x['task_id']:x for x in map(json.loads,z.read(mf).splitlines())}
out=[];arr={}
with np.load('samples.npz',allow_pickle=False) as signals:
 for i,row in enumerate(json.loads(Path('index.json').read_text())):
  d=src[row['id']]
  root=prefix+d['raw_path']+'/capture/episodes/episode_001/'
  frames=[json.loads(z.read(root+'episode.json'))['steps'][0]['observation']['modalities']]
  if len(row['frames'])==3:
   time=row['frames'][1]['depth'][0]
   prev=[s['modalities'] for s in map(json.loads,z.read(root+'stream.jsonl').splitlines()) if (s['modalities'].get('depth') or {}).get('stamp_ns')==time]
   assert len(prev)==1
   frames=prev+frames
  for j,m in enumerate(frames,1):
   k=len(out)
   assert m['depth']['stamp_ns']==row['frames'][j]['depth'][0]
   limit=row['decision'] if j==len(frames) else row['spawn']
   for ch in ['rgb','thermal','depth','lidar']:
    assert m[ch]['receipt_monotonic_ns']<=limit
   for ch in ['rgb','thermal']:
    a=np.load(io.BytesIO(z.read(root+m[ch]['file'])),allow_pickle=False)
    if isinstance(a,np.lib.npyio.NpzFile):a=a['data']
    arr[f'{k}_{ch}']=a
   stamps=[m[c]['stamp_ns'] for c in ['rgb','depth','thermal','lidar']]
   out.append(dict(id=row['id'],i=i,j=j,instruction=d['instruction_tr'],skew_ms=(max(stamps)-min(stamps))/1e6))
for d in src.values():
 if d['category']=='SENSOR_COMMUNICATION_LOSS':
  assert not d['lidar_available_at_decision']
  out.append(dict(id=d['task_id'],instruction=d['instruction_tr'],lidar_missing=True))
assert len(out)==51
np.savez_compressed('camera.npz',**arr)
Path('cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
from collections import Counter
print(Counter(r.get('skew_ms') for r in out))
