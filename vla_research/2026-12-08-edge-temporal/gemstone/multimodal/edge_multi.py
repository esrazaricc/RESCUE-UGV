"""All perception and learned task inference run on the ARM64 board."""
import json,sys,platform,time,resource
from pathlib import Path
import numpy as np
from PIL import Image
from edge_test import pre,boxes
from policy import Policy,state,ACTIONS,INTENTS
from fusion import unpack,sync,evidence,digest
ROOT=Path(__file__).resolve().parent
PREFIX='RESCUE_EDGE '
def emit(o):print(PREFIX+json.dumps(o,allow_nan=False),flush=True)
def main():
    import onnxruntime as ort
    if platform.machine()!='aarch64':raise RuntimeError('ARM64 required')
    model=ROOT/'arzu_best.onnx';weights=ROOT/'policy.npz'
    mh,ph=digest(model.read_bytes()),digest(weights.read_bytes())
    if mh!='8bdddc48ccaa4fe71a67fbc8a19b34b8422e1ade21e9c1ded5596b723923637f' or ph!='f2de0f56d1b322734f2e0869abe9b0108ec683dbb2cf23ac40de58e8e55888e2':raise RuntimeError('model mismatch')
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider']);inp=sess.get_inputs()[0]
    if inp.shape!=[1,3,320,320]:raise RuntimeError('unexpected model shape')
    sess.run(None,{inp.name:np.zeros((1,3,320,320),np.float32)})
    p=Policy();emit({'kind':'ready','machine':platform.machine(),'providers':sess.get_providers(),'model_sha256':mh,'policy_sha256':ph,'no_motion':True})
    last=-1
    for line in sys.stdin:
        req=json.loads(line)
        if req.get('kind')=='finish':break
        t=time.perf_counter();skew=sync(req['stamps_ns']);stamp=req['stamps_ns']['rgb']
        if stamp<=last:raise ValueError('non-increasing stamp')
        last=stamp;arr={k:unpack(k,req['sensors'][k]) for k in ('rgb','depth','thermal')};hashes={k:digest(a.tobytes()) for k,a in arr.items()};decode_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter();x,meta=pre(Image.fromarray(arr['rgb']));b=boxes(sess.run(None,{inp.name:x})[0],meta,.65);visual_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter();ev=evidence(arr['depth'],arr['thermal'],b);fusion_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter();intent,lang=p.intent(req['prompt']);scores=p.scores(lang,state(conf=b[0]['confidence'] if b else 0,track=int(bool(b))));action=ACTIONS[int(scores.argmax())] if intent not in ('STOP','UNSUPPORTED') else 'STOP'
        # Existing policy remains RGB-conditioned. Sensor evidence is reported separately, not a learned multimodal model.
        emit({'kind':'result','id':req['id'],'stamps_ns':req['stamps_ns'],'hashes':hashes,'skew_ms':skew,'boxes':b,'evidence':ev,'intent':intent,'rgb_policy_proposal_only':action,'policy_scores':dict(zip(ACTIONS,map(float,scores))),'decode_ms':decode_ms,'visual_ms':visual_ms,'fusion_ms':fusion_ms,'language_policy_ms':(time.perf_counter()-t)*1000,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'motion_authorized':False})
if __name__=='__main__':main()
