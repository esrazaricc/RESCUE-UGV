import sys,json,hashlib,zipfile,collections,statistics
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1])
root='RESCUE_STOP_SAFETY_DATASET_V1_100_RECORDS/'
def read(p):return z.read(root+p).decode()
def load(p):return list(map(json.loads,read(p).splitlines()))
rows=load('data/processed/accepted_stop_manifest.jsonl')
metrics=load('reports/stop_metrics.jsonl')
m={v['record_id']:v for v in metrics}
assert len(rows)==len(metrics)==len(m)==len({r['record_id'] for r in rows})==100
assert {r['record_id'] for r in rows}==set(m)
out={}
for c in sorted({r['category'] for r in rows}):
    a=[r for r in rows if r['category']==c]
    b=[m[r['record_id']] for r in a]
    assert all(r['category']==c for r in b)
    for r in a:
        s=json.loads(read('data/raw/'+r['task_id']+'/scenario_report.json'))
        assert s['task_id']==r['task_id']
    d=out[c]={'count':len(a),'unique_rgb':len(set(r.get('rgb_sha256') for r in a)-{None})}
    for k in ['tf_available','tf_record_present','odom_verified','physical_stop_verified','lidar_available_at_decision','already_stopped_before_decision']:
        d[k]=dict(collections.Counter(str(r.get(k)) for r in b))
    for k in ['decision_to_verified_stop_s','fault_to_stop_start_s','speed_after_verified_stop_mps','fault_to_stop_distance_m']:
        v=[r[k] for r in b if r.get(k)!=None]
        if v:d[k]=dict(n=len(v),median=statistics.median(v),max=max(v))
    print(c,d,flush=True)
out['all']={'instructions':len(set(r['instruction_tr'] for r in rows)),'tasks':len(set(r['task_id'] for r in rows)),'scene_count':len(set(r['scene_id'] for r in rows)),'accepted_stop':sum(r['dataset_accepted'] and r['decision']=='STOP' for r in rows)}
hashes=dict(x.split('  ',1)[::-1] for x in read('SHA256SUMS.txt').splitlines())
bad=[]
for path,h in hashes.items():
    with z.open(root+path) as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h:bad.append(path)
out['integrity']=dict(checked=len(hashes),mismatches=bad,unlisted=sorted(set(z.namelist())-{root+p for p in hashes}))
print(out['all'],str(out['integrity'])[:300])
Path('stop_audit.json').write_text(json.dumps(out,indent=2))
