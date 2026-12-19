"""Optional offline per-stop analysis. No ROS or Gazebo processes."""
import sys,zipfile,io,json
from pathlib import Path
from refine import refine
def analyze(z,k):
    d=json.loads(z.read(k+'/localization.json'))
    if d.get('target')!=k or not d.get('stop_confirmed') or d.get('status')!='SIM_POSE_REACHED_BURST':
        return dict(status='HOLD',reason=d.get('reason'))
    fit=refine(d)
    if not all(s['passed'] for s in fit['heldout']):return dict(status='HOLD',fit=fit)
    stream=io.BytesIO();stream.name=k+'.zip'
    with zipfile.ZipFile(stream,'w') as f:
        for name in ('views.zip','result.json'):f.writestr(name,z.read(name))
        for r in d['frames']:f.writestr(r['file'],z.read(k+'/'+r['file']))
        f.writestr('localization.json',json.dumps(d))
    from evaluate import evaluate
    return dict(fit=fit,**evaluate(stream))
def main(src):
    if not __debug__:raise RuntimeError('Use standard Python')
    result=dict(motion_authorized=False,registration_validated=False,stops={})
    with zipfile.ZipFile(src) as z:
        for k in ('V001','V003','V004','V002'):
            if k+'/localization.json' not in z.namelist():row=dict(status='NO_CAPTURE')
            else:
                try:row=analyze(z,k)
                except Exception as exc:row=dict(status='HOLD',reason=repr(exc))
            result['stops'][k]=row
            print(k,row['status'],row.get('reason',''),flush=True)
    Path(Path(src).stem+'_review.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main(sys.argv[1])
