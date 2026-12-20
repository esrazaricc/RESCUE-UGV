"""Offline and live simulation evidence. No ROS or velocity publisher."""
from pathlib import Path
import base64,hashlib,math,json,time,threading,io
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from datetime import datetime
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parent
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,data):
    temp=p.with_suffix('.partial')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temp.replace(p)
def preview(p):
    if not p.exists():return ''
    return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
def project_box(raw,box,pose,targets,k):
    conf=box.get('confidence')
    if conf is None or not .5<=float(conf)<=1:return
    x,y,q=pose
    if not all(map(math.isfinite,pose)):return
    left,top,right,bottom=np.clip(np.array(box['box']).astype(int),[0,0,0,0],[320,240,320,240])
    z=raw['depth'];t=raw['thermal']
    if z.shape!=(240,320) or t.shape!=z.shape:return
    hot=(t>30000)&np.isfinite(z)&(z>0)
    v,u=np.where(hot[top:bottom,left:right])
    if len(u)<8:return
    v+=top;u+=left
    depth=z[v,u];forward=.36+depth
    side=(159.5-u)*depth/(160/math.tan(1.3962634/2))
    xy=np.median(np.c_[x+forward*math.cos(q)-side*math.sin(q),y+forward*math.sin(q)+side*math.cos(q)],axis=0).tolist()
    distances=sorted((math.dist(xy,p),key) for key,p in targets.items())
    gap,closest=distances[0]
    if closest!=k or gap>1 or (len(distances)>1 and distances[1][0]-gap<.25):return
    return dict(confidence=float(conf),hot_depth_pixels=len(u),estimated_xy=xy,error_m=gap)
def assess(k,tracks,samples,stop_ok):
    targets={key:t['xy'] for key,t in tracks.items()}
    rec=tracks[k];seen=set();matches=[];box_count=0
    for raw,boxes,pose,stamp,source in samples:
        if pose is None:continue
        sig=hashlib.sha256(b''.join(raw[ch].tobytes() for ch in ('rgb','thermal','depth'))).hexdigest()
        if sig in seen:continue
        seen.add(sig);box_count+=len(boxes)
        for b in boxes:
            result=project_box(raw,b,pose,targets,k)
            if result:
                matches.append(dict(result,stamp_ns=stamp,source=source,content=sig))
                break
    air=len(set(rec['views']))>=2 and rec['sensor_hits']>=2
    ok=bool(stop_ok and air and matches)
    return dict(sim_verified=ok,air_support=air,unique_inputs=len(seen),matches=matches,
                reason='SENSOR_MATCH' if ok else 'STOP_MISSING' if not stop_ok else 'AIR_REVIEW' if not air else 'NO_BOX' if not box_count else 'GROUND_REVIEW')
def post_samples(folder,poses):
    report=load(folder/'ground_review_v2.json')
    for fr in report['frames']:
        ts=fr['stamp']
        if ts<=report['stop_ns']:continue
        with np.load(folder/f'frame_{ts}.npz',allow_pickle=False) as f:
            yield dict(f),fr['boxes'],poses.get(ts),ts,'post_stop'
def replay(root):
    root=Path(root); final=load(root/'result.json')
    tracks=load(root/'discovery.json')['tracks']
    data=initial(root.name,'REPLAY')
    for k,t in tracks.items():add(data,k,t['xy'],'CANDIDATE')
    hist={}
    for item in final['visits']:
        k=item['target_id'];tid=item.get('source_target',k);s=item.get('source_session',root.name)
        folder=root.parent/s/tid
        if s not in hist:hist[s]=load(folder.parent/'localization.json')['amcl_history']
        report=load(folder/'ground_review_v2.json')
        poses={}
        for f in report['frames']:
            ts=f['stamp'];h=min(hist[s],key=lambda p:abs(p['t']-ts))
            if abs(h['t']-ts)<=500000000 and h['speed']<.02 and h['turn']<.03 and all(0<=v<.05 for v in h['variance']):
                poses[ts]=h['xyyaw']
        res=assess(tid,load(folder.parent/'discovery.json')['tracks'],post_samples(folder,poses),item['stop_confirmed'] and report['after_stop']>=3)
        res.update(session=s,pose_source='nearest_stationary_amcl')
        add(data,k,tracks[k]['xy'],'SIM_VERIFIED' if res['sim_verified'] else 'REVIEW',res,preview(folder/'ground_review_last.png'))
    data['phase']='REPLAY_END'
    return data
def initial(session,mode):
    return dict(session=session,mode=mode,phase='SCANNING',events=[],targets={},confirmed_count=0)
def add(data,k,xy,kind,evidence=None,picture=''):
    if any(ev['target']==k and ev['kind']==kind for ev in data['events']):return
    ev=dict(target=k,xy=xy,kind=kind,frame='map',unit='m',seq=len(data['events'])+1,
            time=datetime.now().astimezone().isoformat(timespec='seconds') if data['mode']=='LIVE' else '')
    data['events'].append(ev)
    data['targets'][k]=dict(ev,evidence=evidence,picture=picture)
    data['confirmed_count']=sum(t['kind']=='SIM_VERIFIED' or (t['kind']=='CARRIED' and bool((t.get('evidence') or {}).get('sim_verified'))) for t in data['targets'].values())
    return ev
def notify(out,data,emit,k,xy,kind,evidence=None,picture=''):
    ev=add(data,k,xy,kind,evidence,picture)
    if ev is None:return
    save(out/'alerts77.json',data)
    with (out/'alarms.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(ev)+'\n')
    print(f"\aR77_ALARM {kind} {k} | map X={xy[0]:+.2f} m Y={xy[1]:+.2f} m",flush=True)
    emit('alerts',ev)
def page(data=None):
    src=(BASE/'alarm77.html').read_text(encoding='utf-8')
    return src.replace('/*DATA*/null',json.dumps(data,ensure_ascii=False).replace('<','\\u003c'))
def serve(out):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path=='/':
                buf=page().encode();mime='text/html'
            elif self.path=='/data':
                f=out/'alerts77.json'
                buf=f.read_bytes() if f.exists() else json.dumps(initial(out.name,'LIVE')).encode()
                mime='application/json'
            else:return self.send_error(404)
            self.send_response(200);self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(buf)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(buf)
    srv=ThreadingHTTPServer(('127.0.0.1',8774),Handler)
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    print('R77_ALARM_PANEL http://127.0.0.1:8774/',flush=True)
    return srv
if __name__=='__main__':
    import sys
    data=replay(Path(sys.argv[1]).resolve())
    save(Path('R77_replay.json'),data)
    Path('R77_replay.html').write_text(page(data),encoding='utf-8')
    print('REPLAY',data['confirmed_count'],len(data['targets']))

