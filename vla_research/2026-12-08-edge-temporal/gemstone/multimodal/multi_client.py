"""Read-only exact/near timestamp synchronization; no inference on host."""
import os
import argparse,collections,json,queue,subprocess,threading,time,itertools
from pathlib import Path
import numpy as np
from PIL import Image
from live_client import receive,decode as decode_rgb,PROMPT
from fusion import pack,sync,SHAPES,MAX_SKEW_NS
TOPICS={'rgb':'/rescue_ugv/camera','depth':'/rescue_ugv/depth','thermal':'/rescue_ugv/thermal'}
def decode(k,m):
    if k=='rgb':return decode_rgb(m)
    fmt=m.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[m.pixel_format_type].name
    allowed={'depth':('R_FLOAT32',),'thermal':('L_INT16','L16')}
    dtype=np.dtype('<f4' if k=='depth' else '<u2');width=320*dtype.itemsize
    if fmt not in allowed[k] or (m.width,m.height)!=(320,240) or m.step<width or len(m.data)!=240*m.step:raise ValueError('unexpected '+k+' format/layout '+fmt)
    return np.frombuffer(m.data,np.uint8).reshape(240,m.step)[:,:width].copy().view(dtype).reshape(240,320)
def pick(buf,last,now):
    # Newest complete triplet, all frames <=2 wall seconds old, monotonic each stream.
    eligible={k:[v for v in buf[k] if v[0]>last[k] and 0<=now-v[1]<2] for k in TOPICS}
    for rgb in reversed(eligible['rgb']):
        for d,t in itertools.product(reversed(eligible['depth']),reversed(eligible['thermal'])):
            stamps=[rgb[0],d[0],t[0]]
            if max(stamps)-min(stamps)<=MAX_SKEW_NS:return dict(zip(TOPICS,(rgb,d,t)))
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--frames',type=int,default=8);ap.add_argument('--prompt',default=PROMPT);args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if not 1<=args.frames<=40:raise ValueError('frames 1..40')
    report={'status':'FAILED','no_motion':True,'prompt':args.prompt,'samples':[],'limitations':['stationary simple scene','RGB policy unchanged; independent deterministic thermal-depth candidate evidence','no registration calibration, position estimate, physical camera or motor control']};proc=None;counts={k:0 for k in TOPICS};errors={};formats={};buf={k:collections.deque(maxlen=16) for k in TOPICS};lock=threading.Lock()
    try:
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image as GzImage
        node=Node();callbacks=[]
        def cb(k,m):
            try:
                t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nsec)
                if t<=0:return
                a=decode(k,m)
                with lock:
                    counts[k]+=1;formats[k]=m.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[m.pixel_format_type].name
                    buf[k].append((t,time.monotonic(),a))
            except Exception as e:
                with lock:errors[k]=repr(e)
        for k,topic in TOPICS.items():
            f=lambda m,k=k:cb(k,m);callbacks.append(f)
            if not node.subscribe(GzImage,topic,f):raise RuntimeError('subscribe failed '+k)
        cmd=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','-i',os.environ.get('GEMSTONE_SSH_KEY',str(Path.home()/'.ssh/t3_gemstone')),'-p',os.environ.get('GEMSTONE_SSH_PORT','2222'),os.environ['GEMSTONE_SSH_TARGET'],'cd ~/rescue_edge && .venv/bin/python -u edge_multi.py']
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1);replies=queue.Queue()
        def reader():
            for line in proc.stdout:replies.put(line)
            replies.put(None)
        threading.Thread(target=reader,daemon=True).start();ready=receive(replies,60)
        if ready.get('kind')!='ready' or ready.get('machine')!='aarch64' or ready.get('providers')!=['CPUExecutionProvider']:raise RuntimeError('worker handshake')
        report['board']=ready;print('BOARD_READY',ready,flush=True);last={k:-1 for k in TOPICS}
        for i in range(args.frames):
            deadline=time.monotonic()+90
            while True:
                with lock:
                    if errors:raise RuntimeError(str(errors))
                    group=pick(buf,last,time.monotonic());snapshot=dict(counts)
                if group:break
                if time.monotonic()>deadline:raise TimeoutError('No synchronized triplet: '+str(snapshot))
                time.sleep(.03)
            stamps={k:group[k][0] for k in TOPICS};sync(stamps);last=stamps.copy();payload={k:pack(k,group[k][2]) for k in TOPICS};stem=f'frame_{i:03}'
            Image.fromarray(group['rgb'][2]).save(out/(stem+'_rgb.png'))
            for k in ('depth','thermal'):np.save(out/(stem+'_'+k+'.npy'),group[k][2],allow_pickle=False)
            req={'kind':'frame','id':i,'stamps_ns':stamps,'prompt':args.prompt,'sensors':payload};start=time.monotonic();proc.stdin.write(json.dumps(req)+'\n');proc.stdin.flush();rep=receive(replies,30);rtt=(time.monotonic()-start)*1000
            if rep.get('kind')!='result' or rep.get('id')!=i or rep.get('stamps_ns')!=stamps or rep.get('hashes')!={k:v['sha256'] for k,v in payload.items()} or rep.get('motion_authorized') is not False:raise ValueError('invalid result identity')
            row={**rep,'stem':stem,'round_trip_ms':rtt};report['samples'].append(row);print('MULTI_FRAME',json.dumps(row),flush=True)
        proc.stdin.write('{"kind":"finish"}\n');proc.stdin.flush();proc.stdin.close()
        if proc.wait(timeout=15)!=0:raise RuntimeError('worker exit')
        report['status']='LIVE_MULTISENSOR_LINK_PASS';report['candidate_frames']=sum(x['evidence']['status']=='RGB_THERMAL_DEPTH_CANDIDATE' for x in report['samples'])
    except BaseException as e:report['error']=repr(e);raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        with lock:report.update(sensor_counts=dict(counts),formats=dict(formats),sensor_errors=dict(errors))
        (out/'MULTI_RAPOR.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print(report['status'],flush=True)
if __name__=='__main__':main()
