import argparse, hashlib, json, platform, time, resource
from pathlib import Path
import numpy as np
from policy import Policy, PROMPT, state, INTENTS, ACTIONS
ROOT=Path(__file__).resolve().parent

def pre(image,size=320):
    from PIL import Image
    w,h=image.size; r=min(size/w,size/h); nw,nh=round(w*r),round(h*r)
    left,top=(size-nw)//2,(size-nh)//2
    canvas=Image.new('RGB',(size,size),(114,114,114));canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    return np.ascontiguousarray(np.asarray(canvas,dtype=np.float32).transpose(2,0,1)[None]/255), (r,left,top,w,h)

def boxes(raw,meta,conf=.65):
    a=np.asarray(raw)
    if a.ndim!=3 or a.shape[0]!=1 or a.shape[1]!=5 or not np.isfinite(a).all(): raise ValueError(f'Unexpected raw output: {a.shape}')
    a=a[0].T;a=a[(a[:,4]>=conf)&(a[:,2]>0)&(a[:,3]>0)]
    xy=np.column_stack((a[:,0]-a[:,2]/2,a[:,1]-a[:,3]/2,a[:,0]+a[:,2]/2,a[:,1]+a[:,3]/2)); r,l,t,w,h=meta
    xy[:,[0,2]]=np.clip((xy[:,[0,2]]-l)/r,0,w);xy[:,[1,3]]=np.clip((xy[:,[1,3]]-t)/r,0,h)
    area=(xy[:,2]-xy[:,0])*(xy[:,3]-xy[:,1]);order=np.argsort(-a[:,4]);result=[]
    while len(order) and len(result)<20:
        i=order[0];order=order[1:]
        if area[i]<=0:continue
        result.append({'xyxy':xy[i].tolist(),'confidence':float(a[i,4])})
        inter=np.maximum(0,np.minimum(xy[i,2:],xy[order,2:])-np.maximum(xy[i,:2],xy[order,:2])).prod(1)
        order=order[inter/np.maximum(area[i]+area[order]-inter,1e-9)<=.45]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy-only',action='store_true');ap.add_argument('--prompt',default=PROMPT);ap.add_argument('--runs',type=int,default=3);args=ap.parse_args()
    if not 1<=args.runs<=20:raise ValueError('runs 1..20')
    p=Policy(); intent,lang=p.intent(args.prompt); report={'machine':platform.machine(),'intent':intent,'prompt':args.prompt,'language_scores':dict(zip(INTENTS,map(float,lang))), 'no_motion':True,'policy_training':'synthetic abstract states','policy_sha256':hashlib.sha256((ROOT/'policy.npz').read_bytes()).hexdigest()}
    t=time.perf_counter();scores=p.scores(lang,state());report['no_detection_policy_scores']=dict(zip(ACTIONS,map(float,scores)));report['policy_ms']=(time.perf_counter()-t)*1000
    print('LANGUAGE_AND_POLICY',json.dumps(report,ensure_ascii=False),flush=True)
    if not args.policy_only:
        import onnxruntime as ort
        from PIL import Image,ImageDraw
        opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
        model=ROOT/'arzu_best.onnx';s=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider']);inp=s.get_inputs()[0];assert inp.shape==[1,3,320,320],inp.shape
        report.update(providers=s.get_providers(),onnx_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),imgsz=320,confidence_threshold=.65,samples=[])
        s.run(None,{inp.name:np.zeros((1,3,320,320),np.float32)})
        out=ROOT/'overlays';out.mkdir(exist_ok=True)
        for rec in json.loads((ROOT/'samples/manifest.json').read_text()):
            im=Image.open(ROOT/'samples'/rec['file']).convert('RGB');times=[]
            for _ in range(args.runs):
                start=time.perf_counter();x,meta=pre(im);raw=s.run(None,{inp.name:x})[0];b=boxes(raw,meta);times.append((time.perf_counter()-start)*1000)
            c=b[0]['confidence'] if b else 0.;st=state(conf=c,track=int(bool(b)));sc=p.scores(lang,st);act=ACTIONS[int(sc.argmax())]
            if intent in ('STOP','UNSUPPORTED'): act='STOP'
            row={**rec,'boxes':b,'proposal_only':act,'policy_scores':dict(zip(ACTIONS,map(float,sc))),'latency_ms':times,'median_ms':float(np.median(times))};report['samples'].append(row);print('SAMPLE',json.dumps(row),flush=True)
            draw=ImageDraw.Draw(im)
            for box in b:draw.rectangle(box['xyxy'],outline='red',width=2)
            im.save(out/rec['file'])
        report['median_pipeline_ms']=float(np.median([v for x in report['samples'] for v in x['latency_ms']]))
        report['visibility_correct']=sum(bool(r['boxes'])==r['semantic_visible'] for r in report['samples'])
    report['peak_process_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path=ROOT/('POLICY_RAPOR.json' if args.policy_only else 'EDGE_RAPOR.json');path.write_text(json.dumps(report,indent=2,ensure_ascii=False));print('EDGE_TEST_COMPLETE',path,flush=True)
if __name__=='__main__':main()
