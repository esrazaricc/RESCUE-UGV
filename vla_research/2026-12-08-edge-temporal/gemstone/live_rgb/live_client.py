"""Read-only native Gazebo RGB to persistent SSH worker. No motor or pose calls."""
import os
import argparse,base64,hashlib,io,json,queue,subprocess,threading,time
from pathlib import Path
import numpy as np
from PIL import Image
PREFIX='RESCUE_EDGE '
PROMPT='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
def decode(msg):
    fmt=msg.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[msg.pixel_format_type].name
    if fmt not in ('RGB_INT8','BGR_INT8') or (msg.width,msg.height)!=(320,240) or msg.step<960 or len(msg.data)!=msg.step*240: raise ValueError('unexpected camera layout '+fmt)
    a=np.frombuffer(msg.data,np.uint8).reshape(240,msg.step)[:,:960].reshape(240,320,3)
    return a[:,:,::-1].copy() if fmt=='BGR_INT8' else a.copy()
def digest(b):return hashlib.sha256(b).hexdigest()
def receive(q,seconds):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        line=q.get(timeout=max(.01,deadline-time.monotonic()))
        if line is None: raise RuntimeError('SSH worker closed')
        if line.startswith(PREFIX):return json.loads(line[len(PREFIX):])
        print('REMOTE',line.rstrip(),flush=True)
    raise TimeoutError('No remote reply')
def validate(reply,req,data):
    if reply.get('kind')!='result' or reply.get('id')!=req['id'] or reply.get('stamp_ns')!=req['stamp_ns'] or reply.get('png_sha256')!=digest(data): raise ValueError('Remote frame mismatch')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--frames',type=int,default=8);ap.add_argument('--prompt',default=PROMPT);args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if not 1<=args.frames<=100: raise ValueError('frames 1..100')
    report={'no_motion':True,'source':'live native Gazebo RGB; stationary scene','prompt':args.prompt,'samples':[],'status':'FAILED','limitations':['RGB only, no depth/thermal/odometry input','independent per-frame proposals; no temporal policy training','no physical camera or motor commands']}
    proc=None
    try:
        from gz.transport13 import Node
        from gz.msgs10.image_pb2 import Image as GzImage
        frames=queue.Queue(maxsize=1); errors=[]
        def callback(m):
            try:
                t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nsec)
                if t<=0:return
                data=decode(m);item=(t,time.monotonic(),data)
                try:frames.get_nowait()
                except queue.Empty:pass
                try:frames.put_nowait(item)
                except queue.Full:pass
            except Exception as e:
                if not errors:errors.append(str(e))
        node=Node()
        if not node.subscribe(GzImage,'/rescue_ugv/camera',callback):raise RuntimeError('camera subscription failed')
        cmd=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','-i',os.environ.get('GEMSTONE_SSH_KEY',str(Path.home()/'.ssh/t3_gemstone')),'-p',os.environ.get('GEMSTONE_SSH_PORT','2222'),os.environ['GEMSTONE_SSH_TARGET'],'cd ~/rescue_edge && .venv/bin/python -u edge_live.py']
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        replies=queue.Queue()
        def reader():
            for line in proc.stdout:replies.put(line)
            replies.put(None)
        threading.Thread(target=reader,daemon=True).start()
        ready=receive(replies,60)
        if ready.get('kind')!='ready' or ready.get('machine')!='aarch64' or ready.get('providers')!=['CPUExecutionProvider']:raise RuntimeError('Invalid worker handshake')
        report['board']=ready;print('BOARD_READY',ready,flush=True)
        last=-1
        for i in range(args.frames):
            deadline=time.monotonic()+90
            while True:
                if errors:raise ValueError(errors[0])
                if time.monotonic()>deadline:raise TimeoutError('No fresh camera frame')
                try:t,rx,a=frames.get(timeout=1)
                except queue.Empty:continue
                if t>last and time.monotonic()-rx<2:break
            last=t;buf=io.BytesIO();Image.fromarray(a).save(buf,format='PNG');data=buf.getvalue();name=f'frame_{i:03}.png';(out/name).write_bytes(data)
            req={'kind':'frame','id':i,'stamp_ns':t,'prompt':args.prompt,'png':base64.b64encode(data).decode('ascii')}
            start=time.monotonic();proc.stdin.write(json.dumps(req)+'\n');proc.stdin.flush();reply=receive(replies,30);elapsed=(time.monotonic()-start)*1000;validate(reply,req,data)
            row={**reply,'file':name,'round_trip_ms':elapsed};report['samples'].append(row);print('LIVE_FRAME',json.dumps(row),flush=True)
        proc.stdin.write('{"kind":"finish"}\n');proc.stdin.flush();proc.stdin.close()
        if proc.wait(timeout=15)!=0:raise RuntimeError('worker exit failure')
        report['status']='LIVE_RGB_LINK_PASS'
    except BaseException as e:report['error']=repr(e);raise
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        report['unique_image_hashes']=len(set(x['png_sha256'] for x in report['samples']))
        (out/'LIVE_RAPOR.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print(report['status'],flush=True)
if __name__=='__main__':main()
