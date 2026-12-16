#!/bin/bash
set -eo pipefail
src954=$(cd "$(dirname "$0")" && pwd)
(cd "$src954" && sha256sum -c capture.sha256 --quiet)
cd "${R95_ROOT:-$HOME/rescue_r95}"
export PYTHONPATH="$PWD/deps:$HOME/rescue_r7/deps:$HOME/v4_deps${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS --quiet
out="$PWD/O1_R954_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$out"
trap 'python3 -m zipfile -c "$out.zip" "$out"; echo "KANIT $out.zip"' EXIT
python3 -Bu - "$out" "$src954" "${1:-Enkaz alanını tara, kazazedeleri tespit et, konumlarını hesapla ve güvenli yaklaşma sırasını belirle.}" <<'PY' 2>&1 | tee "$out/log.txt"
import json,time,sys,platform,tempfile,shutil,hashlib,re
from pathlib import Path
import numpy as np
from detect import environment
from inventory import Inventory,Book
from aerial_cascade import AerialCascadeV6
from alignment import alignment
out,src=map(Path,sys.argv[1:3])
cmd=sys.argv[3]
def norm(c):
    return ' '.join(re.findall('[a-zçğıöşü]+',c.replace('İ','i').replace('I','ı').lower()))
def intent(c):
    c=norm(c)
    if set(c.split()) & {'dur','bekle','iptal','durdur','stop'}:return 'STOP'
    if c in ('enkaz alanını tara kazazedeleri tespit et konumlarını hesapla ve güvenli yaklaşma sırasını belirle','enkaz alanını tara','adayları incele'):return 'REVIEW'
    return 'HOLD'
d=dict(mode='BOARD_REPLAY',command=cmd,parser='exact_rules',intent=intent(cmd),machine=platform.machine(),motion_authorized=False,arrival_verified=False,approach_order=None,registration_validated=False,environment=environment(),environment_role='telemetry_only')
def save(status):
    d['status']=status
    (out/'mission.json').write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False))
    print(status,'approach_order=None motion_authorized=False')
if d['intent']!='REVIEW':
    save(d['intent'])
    sys.exit()
save('PENDING')
rows=json.loads((src/'rows.json').read_text())
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/'models').symlink_to(Path.cwd()/'models')
    cfg=json.loads(Path('config.json').read_text())
    cfg['onnx']['intra_op_threads']=4
    cf=root/'aerial_cascade_config.json'
    shutil.copy('aerial_cascade_config.json',cf)
    (root/'config.json').write_text(json.dumps(cfg))
    inv=Inventory.__new__(Inventory)
    inv.net=AerialCascadeV6(cf)
    inv.book=Book();inv.frames=[]
    d['threads']=[m.models['aerial'].s.get_session_options().intra_op_num_threads for m in (inv.net.scan,inv.net.verify)]
    if d['threads']!=[4,4]:raise ValueError('THREADS')
    d['inputs']=[]
    last=0
    for i,r in enumerate(rows):
        if r['file']!=f'air_{i:02d}.npz' or r['target_frame']!='world':raise ValueError('frame')
        alignment(r)
        s=r['stamps_ns'];ts=s['rgb']
        if set(s)!=set(r['cameras']) or set(s)!={'rgb','thermal','depth'} or set(s.values())!={ts} or ts<=last or any(cam['stamp_ns']!=ts for cam in r['cameras'].values()):raise ValueError('sync')
        last=ts
        k=r['cameras']['depth']
        path=src/r['file']
        with np.load(path,allow_pickle=False) as z:a={key:z[key] for key in s}
        t=time.perf_counter()
        inv.feed(ts,a,k['target_from_optical_translation_m'],k['target_from_optical_quaternion_xyzw'],k['intrinsics'])
        ms=round((time.perf_counter()-t)*1000,2)
        d['inputs'].append(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),duplicate=inv.frames[-1]['duplicate'],ms=ms,hdc=environment()))
    report=inv.report()
    (out/'inventory.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    frames={f['stamp']:f for f in inv.frames if not f['duplicate']}
    if not frames:raise ValueError('NO_FRAMES')
    review=[]
    for obj in report['queue']:
        sample=obj['samples'][-1]
        h=next(c for c in frames[sample['stamp_ns']]['hypotheses'] if c['bbox_xyxy']==sample['box'] and c['confidence']==sample['score'])
        review.append(dict(id=obj['id'],world_xy=obj['xy'],r95_m=obj['radius95_max_m'],score=sample['score'],warm_pixels=h['evidence']['thermal_pixels'],views=obj['views']))
    review.sort(key=lambda r:(r['warm_pixels'],-r['r95_m'],r['score'],r['id']))
    d.update(unique=len(frames),review_only=review,review_rule='fewest thermal pixels first, heuristic',required=['current map','same-session robot pose','validated world-map registration','supervisor checks','ground verification'])
    print('REVIEW ONLY',len(review),'unique',len(frames))
    for item in review:print(item)
    import math
    meta=json.loads((src/'streams.json').read_text())['map']
    reg=json.loads((src/'registration.json').read_text())
    d.update(robot=meta,registration=reg,provisional=[],required=['independent registration validation','current costmap and supervisor checks','ground verification'])
    if not review:save('NO_CANDIDATES')
    elif reg.get('status')!='GEOMETRY_CANDIDATE' or reg.get('ground_truth_used') is not False or reg.get('aerial_stamp_ns')!=last or meta['tf_stamp_ns']!=last or abs(meta['stamp_ns']-last)>5000000000:
        save('HOLD_REGISTRATION')
    else:
        tr=reg['world_from_map']
        yaw=math.radians(tr['yaw_deg'])
        for obj in review:
            x,y=np.subtract(obj['world_xy'],tr['xy_m'])
            xy=[math.cos(yaw)*x+math.sin(yaw)*y,-math.sin(yaw)*x+math.cos(yaw)*y]
            distance=math.dist(xy,meta['map_chassis_xyz'][:2])
            d['provisional'].append(dict(id=obj['id'],map_hint=np.round(xy,3).tolist(),straight_line_m=round(distance,3)))
        d['provisional'].sort(key=lambda t:t['straight_line_m'])
        print('DISTANCE ONLY',d['provisional'])
        save('HOLD_UNVALIDATED_TRANSFORM')
PY
