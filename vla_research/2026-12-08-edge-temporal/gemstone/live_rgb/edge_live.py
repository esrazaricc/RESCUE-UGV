"""Remote inference worker; no ROS, simulator state, or motor interfaces."""
import sys,json,base64,io,time,hashlib,platform,resource
from pathlib import Path
import numpy as np
from PIL import Image
from edge_test import pre,boxes
from policy import Policy,state,ACTIONS,INTENTS
ROOT=Path(__file__).resolve().parent
PREFIX='RESCUE_EDGE '
def emit(obj): print(PREFIX+json.dumps(obj,allow_nan=False),flush=True)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import onnxruntime as ort
    if platform.machine()!='aarch64': raise RuntimeError('Expected ARM64 board')
    model=ROOT/'arzu_best.onnx'; weights=ROOT/'policy.npz'
    if sha(model)!='8bdddc48ccaa4fe71a67fbc8a19b34b8422e1ade21e9c1ded5596b723923637f' or sha(weights)!='f2de0f56d1b322734f2e0869abe9b0108ec683dbb2cf23ac40de58e8e55888e2': raise RuntimeError('Model hash mismatch')
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider']); inp=sess.get_inputs()[0]
    if inp.shape!=[1,3,320,320]: raise RuntimeError('Unexpected model input')
    sess.run(None,{inp.name:np.zeros((1,3,320,320),np.float32)})
    p=Policy();emit({'kind':'ready','machine':platform.machine(),'providers':sess.get_providers(),'model_sha256':sha(model),'policy_sha256':sha(weights),'no_motion':True})
    for line in sys.stdin:
        req=json.loads(line)
        if req.get('kind')=='finish': break
        start=time.perf_counter(); data=base64.b64decode(req['png'],validate=True)
        if len(data)>1_000_000: raise ValueError('oversize image')
        im=Image.open(io.BytesIO(data)).convert('RGB')
        if im.size!=(320,240): raise ValueError('expected 320x240')
        x,meta=pre(im);raw=sess.run(None,{inp.name:x})[0];b=boxes(raw,meta,.65);visual=(time.perf_counter()-start)*1000
        start=time.perf_counter();intent,lang=p.intent(req['prompt']); scores=p.scores(lang,state(conf=b[0]['confidence'] if b else 0,track=int(bool(b)))); action=ACTIONS[int(scores.argmax())]
        if intent in ('STOP','UNSUPPORTED'): action='STOP'
        emit({'kind':'result','id':req['id'],'stamp_ns':req['stamp_ns'],'png_sha256':hashlib.sha256(data).hexdigest(),'intent':intent,'language_scores':dict(zip(INTENTS,map(float,lang))),'boxes':b,'proposal_only':action,'policy_scores':dict(zip(ACTIONS,map(float,scores))),'visual_ms':visual,'language_policy_ms':(time.perf_counter()-start)*1000,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
if __name__=='__main__':main()
