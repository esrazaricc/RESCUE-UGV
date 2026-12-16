import json,platform,time,hashlib,traceback,sys
from pathlib import Path
import numpy as np,onnxruntime as ort
sys.path.insert(0,'ref')
from rescue_vla_masked_export_v2 import board,sha
from types import SimpleNamespace
r=dict(machine=platform.machine(),motion_authorized=False,deployment_ready=False,mode='OFFLINE_PRECOMPUTED_INPUTS',trained={},reference=None)
def check(b):
 if not b:raise ValueError('HASH')
def run():
 if r['machine']!='aarch64':raise RuntimeError('ARM64 required')
 if Path('trained.json').exists():
  m=json.load(open('trained.json'));check(sha('inputs.npz')==m['inputs'])
  with np.load('inputs.npz',allow_pickle=False) as d:
   for label,h in m['models'].items():
    p=label+'.onnx';check(sha(p)==h['onnx'])
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
    s=ort.InferenceSession(p,sess_options=o,providers=['CPUExecutionProvider'])
    check(s.get_providers()==['CPUExecutionProvider'])
    rows=[]
    for i,c in enumerate(m['cases']):
     feed={x.name:d[str(i)+'_'+x.name] for x in s.get_inputs()}
     ref=d[str(i)+'_'+label];t=time.perf_counter();y=s.run(None,feed)[0];ms=1000*(time.perf_counter()-t)
     check(np.isfinite(y).all() and y.shape==ref.shape)
     rows.append(dict(**c,ms=ms,proposal=m['actions'][int(y.argmax())],max_error=float(abs(y-ref).max()),parity=bool(np.allclose(y,ref,atol=.0002,rtol=.0001) and ref.argmax()==y.argmax())))
    r['trained'][label]=dict(**h,rows=rows,parity_count=sum(x['parity'] for x in rows))
    print(label,'PARITY',r['trained'][label]['parity_count'],'/',len(rows))
 else:print('REFERENCE_ONLY')
try:run()
except Exception:r['trained_error']=traceback.format_exc()
try:
 board(SimpleNamespace(bundle='ref',out='v2.json'))
 r['reference']=json.load(open('v2.json'))
except Exception:r['reference_error']=traceback.format_exc()
Path('result.json').write_text(json.dumps(r,indent=2,ensure_ascii=False))
