from review174 import review,state174
from replay import focus
from window import complete
from pathlib import Path
import sys,json,hashlib,math
import numpy as np
from PIL import Image,ImageDraw
from modelpath import runtime
def run(d,net):
    rows=json.loads((d/'stamps.json').read_text())
    out={};sheet=Image.new('RGB',(960,278*len(rows)),(13,26,39));pen=ImageDraw.Draw(sheet)
    for idx,(n,ts) in enumerate(rows.items()):
        y=idx*278;seen=set();results=[];best=-1
        for t in ts:
            with np.load(d/f'{n}_{t}.npz') as z:arr={k:z[k] for k in ['rgb','thermal','depth']}
            h=hashlib.sha256(b''.join(x.tobytes() for x in arr.values())).digest()
            if h in seen:continue
            seen.add(h)
            info=net.infer(source='ground',stamp_ns=t,sensor_stamps_ns=dict.fromkeys(arr,t),**arr)
            crops=focus(net,arr,info,n)
            cands=info['candidates']
            supported=[c for c in cands if all(c.get(k) for k in ['rgb_support','thermal_support','depth_valid'])]
            thermal=arr['thermal'].astype(float)/100
            depth=arr['depth']
            valid=np.isfinite(depth)&(depth>.1)&(depth<30)
            warm=(thermal>=300)&(thermal<=318)
            paired=depth[valid&warm] if depth.shape==warm.shape else np.array([])
            evidence=review([info]+crops,depth,arr['thermal'])
            results.append(dict(stamp=t,review=evidence,roi_trials=crops,thermal_hypotheses=info['thermal_hypotheses'],thermal_depth_count=info['thermal_hypothesis_count'], warm_pixels=int(warm.sum()),warm_depth_count=int(paired.size),warm_depth_median_m=float(np.median(paired)) if paired.size else None,candidates=cands,supported=len(supported),max_K=float(thermal.max()),valid_depth=float(valid.mean())))
            score=10000*any(c["ready"] for c in evidence)+1000*any(c["support"] for c in evidence)+len(evidence)+float(valid.mean())
            if score>best:
                best=score
                rgb=Image.fromarray(arr['rgb']);draw=ImageDraw.Draw(rgb)
                for c in evidence:draw.rectangle(c['box'],outline='lime' if c['ready'] else 'orange',width=1)
                sheet.paste(rgb,(0,y+32))
                heat=np.clip((thermal-290)/22,0,1)
                heat=np.stack([heat**.5,heat**2,1-heat],axis=2)
                sheet.paste(Image.fromarray((heat*255).astype('uint8')),(320,y+32))
                sheet.paste(Image.fromarray(np.where(valid,255*(1-np.clip(depth/12,0,1)),0).astype('uint8')),(640,y+32))
        span=(ts[-1]-ts[0])/1e9 if ts else 0
        ok=complete(ts)
        hits=sum(bool(r['supported']) for r in results)
        state='INCOMPLETE' if not ok else ('CANDIDATE_ONLY' if hits else 'NO_MULTIMODAL_MATCH')
        peak=max((r['warm_pixels'] for r in results),default=0)
        if ok and not hits and peak:state='THERMAL_REVIEW'
        if ok and not hits and any(r['thermal_depth_count'] for r in results):state='THERMAL_DEPTH_ONLY'
        state=state174(results,state)
        print(n,'SPAN_S',span,'MAX_WARM_PIXELS',peak)
        pen.text((10,y+8),f'{n.upper()}    RGB   |   {state}    {len(seen)} unique',fill='white')
        pen.text((330,y+8),'THERMAL    290 - 312 K',fill='white');pen.text((650,y+8),'DEPTH    0 - 12 m',fill='white')
        out[n]=dict(state=state,unique=len(seen),span_s=span,full_hits=hits,any_support=any(c['support'] for r in results for c in r['review']),results=results)
        print(n,state,'SYNC',len(ts),'UNIQUE',len(seen),'FULL_HITS',hits,'ANY_SUPPORT',out[n]['any_support'])
    sheet.save(d/'views.png')
    (d/'report.json').write_text(json.dumps(dict(views=out,motion_authorized=False,confirmed_people=0),indent=2,allow_nan=False))
    if any(x['state']=='INCOMPLETE' for x in out.values()):raise RuntimeError('INCOMPLETE_WINDOW')
if __name__=='__main__':run(Path(sys.argv[1]),runtime())
