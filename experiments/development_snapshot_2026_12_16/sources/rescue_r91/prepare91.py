import numpy as np,zipfile,io,json,sys,hashlib
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1]);root=next(n for n in z.namelist() if n.endswith('/verified_manifest.jsonl'))
D=[d for d in map(json.loads,z.read(root).splitlines()) if d['category']=='UNEXPECTED_OBSTACLE']
assert len(D)==7
A={};out=[]
for i,d in enumerate(D):
 base=root.split('/')[0]+'/'+d['raw_path']+'/'
 rep=json.loads(z.read(base+'scenario_report.json'))
 assert rep['lidar_evidence']['lidar_obstacle_verified'] and rep['stop_verified']
 spawn=rep['obstacle']['spawn_request_monotonic_ns'];dec=d['decision_monotonic_ns'];ev=rep['lidar_evidence']['lidar_evidence_monotonic_ns']
 assert spawn<ev<=dec
 b=base+'capture/episodes/episode_001/'
 streams=list(map(json.loads,z.read(b+'stream.jsonl').splitlines()))
 kinds=['rgb','depth','thermal','lidar']
 prev=[q['modalities'] for q in streams if all(0<(q['modalities'].get(k) or {}).get('receipt_monotonic_ns',0)<spawn for k in kinds)]
 m=json.loads(z.read(b+'episode.json'))['steps'][0]['observation']['modalities']
 assert len(prev)>=2
 entry=dict(task=d['task_id'],instruction=d['instruction_tr'],plan=rep['obstacle']['plan'],spawn=spawn,decision=dec,evidence=ev,frames=[])
 for j,v in enumerate(prev[-2:]+[m]):
  item={}
  for k in kinds:
   w=v[k]; t=w['receipt_monotonic_ns']
   assert (spawn<t<=dec if j==2 else t<spawn) and w['stamp_ns']<=d['decision_sim_ns']
   data=z.read(b+w['file'])
   arr=np.load(io.BytesIO(data),allow_pickle=False)
   if k=='lidar':
    arr=arr['ranges'];item['geometry']=[w[q] for q in ['angle_min','angle_increment','range_min','range_max']]
   A[f'{i}_{j}_{k}']=arr
   item[k]=dict(stamp_ns=w['stamp_ns'],received=t,sha256=hashlib.sha256(data).hexdigest())
  entry['frames'].append(item)
 out.append(entry)
Path('pairs.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
np.savez_compressed('pairs.npz',**A)
