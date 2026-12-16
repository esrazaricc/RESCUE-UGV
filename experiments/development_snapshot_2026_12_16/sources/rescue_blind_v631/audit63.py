from pathlib import Path
from collections import Counter
import json,sys,hashlib,zipfile,math
import numpy as np
def audit(folder):
    rows=[json.loads(s) for s in (folder/'tracks.jsonl').read_text().splitlines() if s]
    logs={r['stamp_ns']:r for r in rows}
    od=json.loads((folder/'v6_odom.json').read_text())
    times=np.array([o[0] for o in od])
    files=sorted(folder.glob('v6_*.npz'))
    if not files or not len(times):raise ValueError('MISSING_FRAMES_OR_ODOM')
    by={};prev=None;unique=set();picked=[];last=None;peak=-1;warm=None
    for i,p in enumerate(files):
        with np.load(p,allow_pickle=False) as a:
            t=int(a['stamp_ns'])
            h=tuple(hashlib.blake2b(a[k].tobytes(),digest_size=16).digest() for k in ('rgb','thermal','depth'))
            temp=a['thermal']
            n=int(np.count_nonzero((temp>=30000)&(temp<=31800)))
            if n>peak:peak=n;warm=p
        j=int(np.argmin(abs(times-t)))
        pose=od[j]
        state='unpaired'
        if last is not None and abs(t-pose[0])<=50000000 and abs(last[0]-prev_t)<=50000000:
            d=math.dist(pose[3][:2],last[3][:2])
            angle=2*math.acos(min(1.,abs(float(np.dot(pose[4],last[4])))))
            state='moving' if d>.002 or angle>.005 else 'still'
        c=by.setdefault(state,Counter())
        c['frames']+=1
        if prev is not None:
            for a,b,k in zip(h,prev,('rgb','thermal','depth')):c[k+'_same']+=int(a==b)
            c['all_same']+=int(prev==h)
        if t in logs:
            c['tracker_duplicate']+=int(logs[t]['duplicate'])
            c['candidate_frames']+=int(bool(logs[t]['candidates']))
        else:c['missing_log']+=1
        c['warm12_frames']+=int(n>=12)
        if h not in unique:picked.append(p)
        unique.add(h);prev=h;last=pose;prev_t=t
    result=dict(files=len(files),logs=len(rows),unique_triples=len(unique),peak_warm_pixels=peak,by_state=by)
    for p in sorted(folder.glob('map*.zip')):
        with zipfile.ZipFile(p) as z:
            import io
            with np.load(io.BytesIO(z.read('SLAM_MAP.npz'))) as a:
                result[p.name]=round(float((a['grid']>=0).sum()*float(a['resolution'])**2),3)
    return result,list(dict.fromkeys([picked[i] for i in np.linspace(0,len(picked)-1,min(12,len(picked)),dtype=int)]+[warm]))
if __name__=='__main__':
    folder=Path(sys.argv[1])
    result,images=audit(folder)
    print(json.dumps(result,indent=2))
    dest=Path(sys.argv[2])
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(result,indent=2))
        for p in images+[folder/n for n in ['tracks.jsonl','events.jsonl','v6_odom.json']]+list(folder.glob('map*.zip'))+list(folder.glob('blind-*.out')):
            if p.is_file():z.write(p,p.name)
    print(dest)
