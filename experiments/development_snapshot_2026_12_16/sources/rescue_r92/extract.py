import json,zipfile,io,sys,numpy as np
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1])
manifest=next(n for n in z.namelist() if n.endswith('/verified_manifest.jsonl'))
root=manifest.split('/')[0]+'/'
D=list(map(json.loads,z.read(manifest).splitlines()))
rows=[];arrays={}
for d in D:
 if d['category']=='SENSOR_COMMUNICATION_LOSS':continue
 obstacle=d['category']=='UNEXPECTED_OBSTACLE'
 p=root+d['raw_path']+'/'
 a=json.loads(z.read(p+'scenario_report.json'))
 b=p+'capture/episodes/episode_001/'
 m=json.loads(z.read(b+'episode.json'))['steps'][0]['observation']['modalities']
 t=d['decision_monotonic_ns']
 bound=a['obstacle']['spawn_request_monotonic_ns'] if obstacle else t
 if obstacle:
  assert a['lidar_evidence']['lidar_obstacle_verified'] and bound<a['lidar_evidence']['lidar_evidence_monotonic_ns']<=t
 stream=[x['modalities'] for x in map(json.loads,z.read(b+'stream.jsonl').splitlines())]
 keys=['depth','lidar']
 prior=[v for v in stream if all(0<(v.get(k) or {}).get('receipt_monotonic_ns',0)<bound and v[k]['stamp_ns']<m[k]['stamp_ns'] for k in keys)]
 if obstacle:frames=[prior[-2],prior[-1],m]
 else:frames=[min(prior,key=lambda v:abs((m['depth']['stamp_ns']-v['depth']['stamp_ns'])/1e9-2.5)),m]
 item=dict(id=d['task_id'],category=d['category'],decision=t,spawn=bound if obstacle else None,frames=[])
 for j,v in enumerate(frames):
  meta={}
  for k in keys:
   q=v[k];assert q['receipt_monotonic_ns']<=t and q['stamp_ns']<=d['decision_sim_ns']
   ar=np.load(io.BytesIO(z.read(b+q['file'])),allow_pickle=False)
   if k=='lidar':
    ar=ar['ranges'];meta['geometry']=[q[h] for h in ('angle_min','angle_increment','range_min','range_max')]
   elif isinstance(ar,np.lib.npyio.NpzFile):ar=ar['data']
   assert ar.dtype.kind=='f' and ar.shape==((360,) if k=='lidar' else (240,320))
   arrays[f'{len(rows)}_{j}_{k}']=ar
   meta[k]=[q['stamp_ns'],q['receipt_monotonic_ns']]
  item['frames'].append(meta)
 rows.append(item)
assert len(rows)==42
Path('index.json').write_text(json.dumps(rows,indent=1))
np.savez_compressed('samples.npz',**arrays)
