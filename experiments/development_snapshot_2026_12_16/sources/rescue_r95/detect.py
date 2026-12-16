import time,json,sys,platform,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from alignment import alignment
from inventory import Inventory

def environment():
    for d in Path('/sys/bus/iio/devices').glob('iio:device*'):
        try:
            def read(k):return (d/k).read_text().strip()
            if read('name').lower()!='hdc2010':continue
            def value(k):
                offset=float(read(k+'_offset')) if (d/(k+'_offset')).exists() else 0
                return round((float(read(k+'_raw'))+offset)*float(read(k+'_scale'))/1000,3)
            return dict(sensor='HDC2010',C=value('in_temp'),RH=value('in_humidityrelative'))
        except (OSError,ValueError):continue
    return None

def run(src,out,mode):
    rows=json.loads((src/'rows.json').read_text())
    inv=Inventory()
    elapsed=[]
    records=[]
    for i,r in enumerate(rows):
        file=r['file']
        if file!=f'air_{i:02d}.npz':raise ValueError('file index')
        s=r['stamps_ns']
        if set(s)!={'rgb','thermal','depth'} or len(set(s.values()))!=1 or s['rgb']<=0:raise ValueError('sync')
        with np.load(src/file,allow_pickle=False) as z:a={k:z[k] for k in s}
        if not r.get('cameras'):
            records.append(dict(skipped=r.get('error','NO_TF')))
            continue
        alignment(r)
        cam=r['cameras']['depth']
        if r['target_frame']!='world' or any(v['stamp_ns']!=s['rgb'] for v in r['cameras'].values()):raise ValueError('metadata')
        start=time.monotonic()
        inv.feed(s['rgb'],a,cam['target_from_optical_translation_m'],cam['target_from_optical_quaternion_xyzw'],cam['intrinsics'])
        ms=round((time.monotonic()-start)*1000,2)
        frame=inv.frames[-1]
        records.append(dict(stamp=s['rgb'],environment=environment(),duplicate=frame['duplicate'],ms=ms))
        if frame['duplicate']:continue
        elapsed.append(ms)
        im=Image.fromarray(a['rgb'])
        draw=ImageDraw.Draw(im)
        for t in inv.book.rows:
            p=t['samples'][-1]
            if p['stamp_ns']!=s['rgb']:continue
            b=p['box']
            draw.rectangle(tuple(b),outline='yellow',width=2)
            draw.text((b[0],max(0,b[1]-15)),t['id']+' %.2f'%p['score'],fill='yellow',stroke_width=1,stroke_fill='black')
        im.save(out/f'view_{i:02d}.png')
        print('320',frame['scan320'],'640',frame['verify640'],'RGB+T+D',frame['supported'],'ms',ms,flush=True)
    d=inv.report()
    d.update(mode=mode,machine=platform.machine(),records=records,environment_role='telemetry_only',status='ANALYZED' if elapsed else 'NO_USABLE_TRIPLET')
    (out/'result.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    print(mode,d['status'],'unique',len(elapsed),'candidates',d['candidate_count'],'motion_authorized=False')
    for t in d['queue']:print(t['id'],'world xy',t['xy'],'r95_m',t['radius95_max_m'])
    if not elapsed:raise SystemExit(2)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
