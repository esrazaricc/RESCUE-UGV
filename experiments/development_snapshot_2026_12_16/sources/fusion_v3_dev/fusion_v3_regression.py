"""Frozen V3 comparison on prior Gemstone results, not accuracy or motion test."""
import argparse, collections, hashlib, io, json, tarfile, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from fusion_v3 import evidence_v3
MODEL='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'
CAND='RGB_THERMAL_DEPTH_CANDIDATE'
def sha(b): return hashlib.sha256(b).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def eval_row(ident,episode,old,boxes,depth,thermal):
    ev=evidence_v3(depth,thermal,boxes)
    check(ev['motion_authorized'] is False and ev['registration_validated'] is False,'unexpected authorization')
    return dict(id=ident,episode=episode,old=old==CAND,new=ev['status']==CAND,old_status=old,new_status=ev['status'],evidence=ev)
def summary(rows):
    return dict(count=len(rows),old_candidates=sum(r['old'] for r in rows),new_candidates=sum(r['new'] for r in rows),retained=sum(r['old'] and r['new'] for r in rows),lost=sum(r['old'] and not r['new'] for r in rows),added=sum(not r['old'] and r['new'] for r in rows),both_negative=sum(not r['old'] and not r['new'] for r in rows))
def live(path):
    rows=[]
    with zipfile.ZipFile(path) as z:
        report=json.loads(z.read('MULTI_RAPOR.json'))
        check(report['status']=='LIVE_MULTISENSOR_LINK_PASS' and report['board']['model_sha256']==MODEL and report['board']['no_motion'] is True,'live identity')
        for r in report['samples']:
            stem=r['stem']; arrays={}
            for k in ('rgb','depth','thermal'):
                raw=z.read(stem+'_'+k+('.png' if k=='rgb' else '.npy'))
                a=np.array(Image.open(io.BytesIO(raw)).convert('RGB')) if k=='rgb' else np.load(io.BytesIO(raw),allow_pickle=False)
                check(sha(a.tobytes())==r['hashes'][k],stem+' '+k+' hash'); arrays[k]=a
            check(max(r['stamps_ns'].values())-min(r['stamps_ns'].values())<=20_000_000 and r['motion_authorized'] is False,stem+' sync/safety')
            rows.append(eval_row(stem,'live',r['evidence']['status'],r['boxes'],arrays['depth'],arrays['thermal']))
    check(len(rows)==8,'live count'); return rows

def full(path,archive):
    with tarfile.open(archive,'r:*') as t:
        report=json.load(t.extractfile('fusion_full/FUSION_FULL_RAPOR.json'))
    s=report['summary']; check(s['model_sha256']==MODEL and s['processed']==491 and s['errors']==0 and s['motion_authorized'] is False,'full report identity')
    old={r['id']:r for r in report['rows']}; rows=[]
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('fusion_full/manifest.json'))['samples']; check(len(manifest)==len(old)==491 and len({r['id'] for r in manifest})==491,'count/unique')
        for m in manifest:
            r=old[m['id']]; check(r['stamp_ns']==m['stamp_ns'] and r['episode']==m['episode'] and r['motion_authorized'] is False,'row mismatch '+m['id'])
            stamps=[v['stamp_ns'] for v in m['modalities'].values()]; check(len(stamps)==3 and max(stamps)-min(stamps)<=20_000_000,'sync')
            arrays={}
            for k,info in m['modalities'].items():
                raw=z.read('fusion_full/'+info['path']); check(sha(raw)==info['sha256'],'hash '+m['id']+' '+k)
                if k!='rgb': arrays[k]=np.load(io.BytesIO(raw),allow_pickle=False)
            rows.append(eval_row(m['id'],m['episode'],r['fusion']['status'],r['boxes'],arrays['depth'],arrays['thermal']))
    check(summary(rows)['old_candidates']==66,'baseline count'); return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--downloads',type=Path,required=True); ap.add_argument('--live-only',action='store_true'); args=ap.parse_args(); d=args.downloads
    groups={'live':live(d/'GEMSTONE_MULTIMODAL_V2_KANIT.zip')}
    if not args.live_only: groups['full']=full(d/'RESCUE_FUSION_FULL.zip',d/'RESCUE_GEMSTONE_KANIT.tar.gz')
    result={'model_sha256':MODEL,'motion_authorized':False,'registration_validated':False,'cached_boxes':True,'ground_truth_available':False,'summaries':{k:summary(v) for k,v in groups.items()},'by_episode':{e:summary([r for r in groups.get('full',[]) if r['episode']==e]) for e in sorted({r['episode'] for r in groups.get('full',[])})},'limitations':['Regression against prior candidate outputs, not independent semantic truth.','Cached YOLO boxes; no new inference, no motion or localization.','Repeated frames are correlated.'],'rows':groups}
    out=Path(__file__).resolve().parent/('FUSION_V3_LIVE_REGRESSION.json' if args.live_only else 'FUSION_V3_REGRESSION.json'); out.write_text(json.dumps(result,indent=2,allow_nan=False)); print('FUSION_V3_REGRESSION_COMPLETE',json.dumps({k:v for k,v in result.items() if k!='rows'})); print(out)
if __name__=='__main__': main()
