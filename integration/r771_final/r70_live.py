"""R70 • Sevde V2 stationary dual-view experiment. Run from ~/R70 with .venv/bin/python."""
import os, sys, time, json, signal, secrets, subprocess, argparse, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np

B = Path.cwd()
K = ('rgb','thermal','depth')
VIEWS = ('aerial','r50b')
def select(buffers,view,last):
    for a in sorted(buffers[view],reverse=True):
        if a <= last or len(buffers[view][a]) != 3: continue
        for g in sorted(buffers['ground'],reverse=True):
            if last < g <= a <= g+500_000_000 and len(buffers['ground'][g])==3:
                return g,a

def iou(x,y):
    def area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    common=area([max(x[0],y[0]),max(x[1],y[1]),min(x[2],y[2]),min(x[3],y[3])])
    return common/max(1,area(x)+area(y)-common)

def candidates(result,view,stamp):
    rows=[]
    for c in result['candidates']:
        b=list(map(float,c['bbox_xyxy']))
        raw_confidence=c.get('confidence')
        p=None if raw_confidence is None else float(raw_confidence)
        if len(b)!=4 or not np.isfinite(b).all() or (p is not None and not 0<=p<=1) or b[2]<=b[0] or b[3]<=b[1]:
            raise ValueError('INVALID_CANDIDATE')
        rows.append(dict(view=view,stamp=stamp,box=b,confidence=p))
    missing=sum(row['confidence'] is None for row in rows)
    if missing:
        print('CONFIDENCE_UNAVAILABLE',view,stamp,missing,'OF',len(rows),flush=True)
    return rows

def evidence(path):
    report=json.loads((path/'live_pairs.json').read_text())
    multi=ties=first=0
    for line in (path/'decisions.jsonl').read_text().splitlines():
        rec=json.loads(line)
        ack=rec['manager_ack']
        if not ack['accepted'] or ack['decision']!='VERIFY':continue
        model=rec['model']
        scores=[float(model['target_logits'][i]) for i in range(len(rec['slots'])) if model['target_mask'][i]]
        if len(scores)<2:continue
        multi+=1
        first+=int(rec['selected']==0)
        ranked=sorted(scores,reverse=True)
        ties+=int(ranked[0]==ranked[1])
    print('MULTI',multi,'FIRST',first,'EXACT_TOP_TIES',ties)
    print('PAIR  IOU  A/B confidence  A/B warm  A/B valid_depth')
    for pair in report['possible_pairs']:
        keys=[pair['a'],pair['b']]
        print('/'.join(keys),pair['iou'],*['/'.join(str(report['tracks'][k].get(f,'?')) for k in keys)
             for f in ('confidence','warm_fraction','depth_fraction')])
    print('UNRESOLVED',report['unresolved'])

def probe(v,model,inp,slots,command):
    # Same images and same set. Only reorder the current candidate rows.
    n=len(slots)
    trials=[]
    for shift in range(n):
        order=list(range(shift,n))+list(range(shift))
        trial=inp.copy()
        for key in ('features','feature_valid','mm'):
            trial[key]=inp[key].copy()
            trial[key][0,:n]=inp[key][0,order]
        ordered=[dict(slots[j],slot=i) for i,j in enumerate(order)]
        y,ms=model.infer(trial)
        p=v.decision(y,ordered,command,'ORDER_PROBE_ONLY',ms)
        t=p['selected_target']
        scores=sorted([p['target_logits'][i] for i in range(n) if p['target_mask'][i]],reverse=True)
        trials.append(dict(action=p['raw_action'],slot=p['raw_target_slot'],track=t and t['target_id'],
                           margin=scores[0]-scores[1] if len(scores)>1 else None))
    distinct=len({(inp['features'][0,i].tobytes(),inp['feature_valid'][0,i].tobytes()) for i in range(n)})
    valid=all(t['action']=='VERIFY' and t['track'] and t['margin'] is not None and t['margin']>1e-6 for t in trials)
    stable=valid and len({t['track'] for t in trials})==1
    return dict(distinct_rows=distinct,n=n,stable=stable,trials=trials)


def pack(v,g,a,gn,an,cmd,rows):
    # Use the export's initial tensors. Supply only current observations, no invented map or track.
    env=dict(schema='rescue_perception_v9',motion_authorized=False,frame_id='map',
             stamp_ns=an,target_count=0,targets=[])
    d,_=v.packet(g,a,env,gn,an,cmd)
    slots=[]
    if len(rows)>16: raise ValueError('VLA_SLOT_OVERFLOW')
    for i,c in enumerate(rows):
        air=c['view']!='ground'
        values=dict(air_present=int(air),ground_present=int(not air),air_map_present=0,ground_map_present=0)
        if not air: values['ground_age']=(an-gn)/500_000_000
        prefix='air_' if air else 'ground_'
        for field,key in [('warm_fraction','warm_fraction'),('depth_fraction','valid_fraction')]:
            if field in c:
                values[prefix+key]=c[field]
        for k,x in values.items():
            j=v.FEATURES.index(k)
            d['features'][0,i,j]=x
            d['feature_valid'][0,i,j]=True
        d['mm'][0,i]=True
        slots.append(dict(c,slot=i,target_id=c.get('track') or f"{c['view']}-{c['stamp']}-{i}"))
    return d,slots

class Tracks:
    """Short stationary run only. Never merge different cameras."""
    def __init__(self):
        self.tracks={}
        self.attempts={}
        self.repeated=set()
    def update(self,rows):
        links=[]
        for c in rows:
            links.append([k for k,b in self.tracks.items() if b['view']==c['view']
                          and c['stamp']>b['stamp'] and iou(b['box'],c['box'])>=.5])
        for c,ids in zip(rows,links):
            if ids and (len(ids)!=1 or sum(ids[0] in z for z in links)!=1):
                c['track']='?'
                continue
            k=ids[0] if ids else c['view']+'-'+str(len(self.tracks)+1)
            c['track']=k
            self.tracks[k]=c
    def eligible(self,rows):
        return [r for r in rows if r['track']!='?' and r['track'] not in self.repeated
                and self.attempts.get(r['track'],0)<2]
    def complete(self,manager,rows):
        p=manager.pending
        result=manager.finish(rows)
        if p and result=='BOX_REPEATED':
            self.repeated.add(p['track'])
        return result
    def count(self,t):
        k=t['track']
        self.attempts[k]=self.attempts.get(k,0)+1

def audit(path):
    from collections import Counter
    tracks=Tracks()
    counts=Counter()
    frames=0
    with open(path) as f:
        for line in f:
            r=json.loads(line)
            rows=r.get('detections',r['slots'])
            tracks.update(rows)
            frames+=1
            if r['manager_ack']['decision']=='VERIFY' and r['manager_ack']['accepted']:
                t=next((s for s in r['slots'] if s['slot']==r['selected']),None)
                if t:
                    hit=next((c for c in rows if c['box']==t['box'] and c['view']==t['view']),None)
                    counts[hit['track'] if hit else '?']+=1
    print('FRAMES',frames,'VERIFY_BY_IMAGE_TRACK',dict(counts))

def measure(rows,g,a):
    for r in rows:
        raw=g if r['view']=='ground' else a
        h,w=raw['thermal'].shape
        x,y,u,v=r['box']
        sl=np.s_[max(0,int(y)):min(h,max(0,int(np.ceil(v)))),max(0,int(x)):min(w,max(0,int(np.ceil(u))))]
        t=raw['thermal'][sl]
        z=raw['depth'][sl]
        if t.size:
            r['warm_fraction']=round(float((t>30000).mean()),4)
            r['depth_fraction']=round(float((np.isfinite(z)&(z>0)).mean()),4)

def alignment(masks):
    if any(k not in masks for k in VIEWS):return None
    a,b=[masks[k] for k in VIEWS]
    scores=[int((a[:640-i]&b[i:]).sum()) for i in range(81)]
    dy=int(np.argmax(scores))
    overlap=scores[dy]/max(1,int(a.sum()),int(b.sum()))
    return dict(dy=dy,overlap=round(overlap,4),ok=bool(abs(dy-37)<=4 and overlap>=.5))

def summarize(path,masks=None):
    observations={}
    repeated=set()
    actions={}
    slots={}
    with open(path) as f:
        for line in f:
            rec=json.loads(line)
            repeated.update(rec['box_repeated_tracks'])
            for r in rec['detections']:
                if r['track']!='?':observations.setdefault(r['track'],[]).append(r)
            act=rec['model_action']
            actions[act]=actions.get(act,0)+1
            if rec['manager_ack']['accepted'] and rec['manager_ack']['decision']=='VERIFY':
                k=str(rec['selected'])
                slots[k]=slots.get(k,0)+1
    items={}
    for k,rows in observations.items():
        if k not in repeated or rows[0]['view'] not in VIEWS:continue
        item=dict(view=rows[0]['view'],box=np.median([r['box'] for r in rows],axis=0).tolist(),frames=len(rows))
        for field in ['confidence','warm_fraction','depth_fraction']:
            values=[r[field] for r in rows if r.get(field) is not None]
            if field=='confidence':item['scored_frames']=len(values)
            if values:item[field]=round(float(np.median(values)),4)
        items[k]=item
    geom=alignment(masks or {})
    if masks is not None and geom is None:geom=dict(ok=False,dy=None,reason="MISSING_VIEW")
    dy=geom['dy'] if geom else 37
    links={k:[] for k in items}
    if geom is None or geom['ok']:
        for k,p in items.items():
            if p['view']!='aerial':continue
            x,y,u,v=p['box']
            for j,q in items.items():
                if q['view']!='r50b':continue
                score=iou([x,y+dy,u,v+dy],q['box'])
                if score>=.35:
                    links[k].append((j,score))
                    links[j].append((k,score))
    pairs=[]
    used=set()
    for k,options in links.items():
        if items[k]['view']=='aerial' and len(options)==1:
            j,score=options[0]
            if len(links[j])==1:
                pairs.append(dict(a=k,b=j,iou=round(score,3)))
                used.update([k,j])
    report=dict(model_actions=actions,accepted_verify_slots=slots,geometry=geom or 'NOMINAL_ONLY',
                dy_px=dy,tracks=items,possible_pairs=pairs,unresolved=sorted(set(items)-used),
                confirmed_victim_count=None,motion_authorized=False)
    dest=path.parent/('live_pairs.json' if masks is not None else 'offline_pairs.json')
    dest.write_text(json.dumps(report,indent=2))
    print('MODEL',actions,'VERIFY_SLOTS',slots)
    print('GEOMETRY',report['geometry'],'DY',dy,'POSSIBLE_PAIRS',len(pairs))
    for pair in pairs:print('PAIR',pair)
    print('UNRESOLVED',report['unresolved'],'REPORT',dest)
    return report

def gate(manager,request,source):
    if request['raw_action']=='VERIFY' and request['selected_target'] is None:
        return dict(decision='HOLD',accepted=False,reason='NO_ELIGIBLE_SELECTION',source='LOCAL_FILTER')
    return manager.apply_model(request,source)


def stationary(base):
    class Stationary(base):
        view='aerial'
        pending=None
        current=None
        ack=None
        def _operator(self,d):
            if d and d.get('cmd')=='STOP': self.halt()
        def halt(self):
            if self.state!='STOPPED':
                self._decision(dict(decision_id=secrets.token_hex(8),decision='STOP',source='interlock'))
        def out(self,key,d):
            if key=='ack': self.ack=d
            if key in ('r18_task','verify','mark','reports'): raise RuntimeError('OUTPUT_DISABLED')
            if key!='aerial': super().out(key,d)
        def _check(self,d):
            if not isinstance(d,dict): return 'INVALID'
            if d.get('decision')=='STOP': return super()._check(d)
            if d is not self.current: return 'LOCAL_ONLY'
            if d['decision'] not in ('EXPLORE','VERIFY'): return 'OBSERVATION_ONLY'
            return super()._check(d)
        def victim(self,tid):
            return next((s for s in self.slots if s['target_id']==tid),None)
        def _do_explore(self,d):
            self.view=VIEWS[1-VIEWS.index(self.view)]
            self.set_state('EXPLORING',None)
            return dict(next_camera=self.view)
        def _do_verify(self,d):
            self.pending=self.victim(d['target_id'])
            self.set_state('VERIFYING',d['target_id'])
            return dict(reobserve=self.pending['view'])
        def _do_stop(self,d):
            self.pending=None
            return super()._do_stop(d)
        def finish(self,rows):
            if self.state=='STOPPED': return 'STOPPED'
            result=None
            if self.pending:
                p=self.pending
                matches=[c for c in rows if c['view']==p['view'] and c['stamp']>p['stamp']
                         and iou(c['box'],p['box'])>=0.5]
                result=['NOT_SEEN','BOX_REPEATED','AMBIGUOUS'][min(len(matches),2)]
                if result=='BOX_REPEATED' and matches[0].get('track')!=p.get('track'):
                    result='AMBIGUOUS'
                self.event(result,target_id=p['target_id'])
                self.pending=None
            elif self.state=='EXPLORING':
                result='VIEW_ACQUIRED'
                self.event(result,camera=self.view)
            self.set_state('IDLE',None)
            return result
        def apply_model(self,p,source='R70_ONNX'):
            self.slots=p['target_slots']
            t=p['selected_target']
            action=p['raw_action']
            self.current=dict(schema='rescue_vla_decision_v1',decision_id=secrets.token_hex(8),
                decision=action,source=source,target_id=t['target_id'] if t and action=='VERIFY' else None)
            self.ack=None
            try: self._decision(self.current)
            finally: self.current=None
            if not self.ack: raise RuntimeError('NO_ACK')
            return self.ack
    return Stationary

PAGE="""<!doctype html><meta charset=utf-8><title>R70</title>
<style>body{background:#101d27;color:#eff7f7;font:18px system-ui;max-width:1024px;margin:4% auto}
b{color:#69ebc1}img{width:48%;vertical-align:top}pre{white-space:pre-wrap}</style>
<h2>R70 · Enkaz gözlemi</h2><b>Gazebo · Hareket kapalı · Kutular geçici adaylardır</b>
<p id="info">Sensör bekleniyor</p><img id="ground"> <img id="air"><pre id="details"></pre>
<script>async function poll(){try{let s=await(await fetch('/data')).json();
info.textContent=s.status+'  ·  '+(s.view||'')+'  ·  '+(s.n||0);
if(s.g){ground.src=s.g;air.src=s.a;delete s.g;delete s.a}
details.textContent=JSON.stringify(s,null,2)}catch{info.textContent='Bağlantı kesildi'}setTimeout(poll,900)}poll()</script>"""
def panel():
    class Handler(BaseHTTPRequestHandler):
        data=b'{"status":"WAIT"}'
        def log_message(self,*args): pass
        def do_GET(self):
            data=self.path=='/data'
            self.send_response(200)
            self.send_header('Content-Type',('application/json' if data else 'text/html')+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(self.data if data else PAGE.encode())
    server=ThreadingHTTPServer(('127.0.0.1',8767),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return Handler

def project68(rows,a,view):
    # Axial depth and nominal camera intrinsics from R49 registration.py.
    for c in rows:
        if c['view']!=view:continue
        l,t,r,b=np.clip(c['box'],0,640)
        x,y=int(l),int(t)
        sl=np.s_[y:int(np.ceil(b)),x:int(np.ceil(r))]
        z=a['depth'][sl]
        valid=np.isfinite(z)&(z>=24)&(z<=30.5)
        hot=(a['thermal'][sl]>30000)&valid
        for label,mask in [('surface',valid),('warm_xyz',hot)]:
            v,u=np.where(mask)
            if len(u)<8:continue
            depth=z[v,u]
            pts=np.c_[(2 if view=='r50b' else 0)+(319.5-y-v)*depth/554.2562584,
                      (319.5-x-u)*depth/554.2562584,30-depth]
            c[label]=np.median(pts,axis=0).tolist()

def align68(d,occupied):
    import registration as reg,hashlib
    from scipy.spatial import cKDTree
    grid=occupied.reshape(320,2,320,2).any(axis=(1,3))
    grid[:15]=grid[-15:]=False;grid[:,:15]=grid[:,-15:]=False
    clouds=[]
    for i,name in enumerate(VIEWS):
        with np.load(d/(name+'.npz'),allow_pickle=False) as data:
            im={k:data[k] for k in ('depth','thermal')}
        row=dict(pose=dict(xyz=[2*i,0,30],rpy=[0,np.pi/2,0]),
                 images={k:dict(sha256=hashlib.sha256(x.tobytes()).hexdigest()) for k,x in im.items()})
        clouds.append(reg.cloud(row,im))
    if min(map(len,clouds))<100:raise ValueError('INSUFFICIENT_SCENE_DEPTH')
    trials=reg.search(grid,clouds[0])
    score,yaw,offset=trials[0]
    other=max((s for s,a,_ in trials if abs((a-yaw+180)%360-180)>=10),default=0)
    held=reg.rotate(clouds[1],yaw)+offset
    ref=reg.centers(grid)
    def coverage(p,q):return float((cKDTree(p).query(q)[0]<=.25).mean())
    a,b=coverage(ref,held),coverage(held,ref)
    return dict(yaw=yaw,offset=offset,iou=score,alternative=other,depth_to_map=a,map_to_depth=b,
                preview_ok=bool(score>=.25 and max(map(abs,offset))<1.5 and score-other>=.03 and min(a,b)>=.50))

def path68(occupied,start,goal,avoid):
    import math
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from geometry import inspect_path
    free=~occupied.copy()
    free[[0,-1],:]=False;free[:,[0,-1]]=False
    free=distance_transform_edt(free)>.50/.05
    yy,xx=np.indices(free.shape)*.05-15.975
    for x,y in avoid:free&=(xx-x)**2+(yy-y)**2>1.30**2
    x,y=[math.floor((i+16)*20) for i in start]
    if not(0<=x<640 and 0<=y<640 and free[y,x]):return dict(status='START_BLOCKED')
    root=y*640+x
    us=[];vs=[];ws=[]
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        m=free&np.roll(free,(-dy,-dx),(0,1))&np.roll(free,-dy,0)&np.roll(free,-dx,1)
        u=np.flatnonzero(m)
        us.append(u);vs.append(u+dy*640+dx);ws.append(np.full(u.size,math.hypot(dx,dy)))
    graph=coo_matrix((np.concatenate(ws),(np.concatenate(us),np.concatenate(vs))),shape=(free.size,)*2).tocsr()
    dist,prev=dijkstra(graph,directed=False,indices=root,return_predecessors=True)
    radius=np.hypot(xx-goal[0],yy-goal[1])
    ids=np.flatnonzero((radius>=1.6)&(radius<=2.3)&np.isfinite(dist.reshape(free.shape)))
    def pos(i):return [float(xx.flat[i]),float(yy.flat[i])]
    def mask(ok):return np.where(ok[::-1],254,0).astype('uint8').tobytes()
    raw=mask(~occupied)
    for i in ids[np.argsort(dist[ids])]:
        end=pos(i)
        near=[a+.8*(b-a) for a,b in zip(end,goal)]
        if inspect_path([end,near],end,near,raw)['passed']:break
    else:return dict(status='NO_VIEWPOINT')
    length=float(dist[i])*.05
    route=[end]
    while i!=root:
        i=prev[i]
        if i<0:return dict(status='NO_ROUTE')
        route.append(pos(i))
    route=[start]+route[::-1]
    if not inspect_path(route,start,end,mask(free))['passed']:return dict(status='PATH_REJECTED')
    return dict(status='PREVIEW_ONLY',points=route,length_m=math.dist(start,pos(root))+length,
                yaw_rad=math.atan2(goal[1]-end[1],goal[0]-end[0]))

def process68(d):
    from PIL import Image,ImageDraw
    import registration as reg
    report=json.loads((d/'live_pairs.json').read_text())
    logs=[json.loads(s) for s in (d/'decisions.jsonl').read_text().splitlines()]
    out=dict(motion_authorized=False,registration_validated=False,frame='map_candidate',candidates=[],status='HOLD')
    def save(reason):
        out['status']=reason
        (d/'r70.json').write_text(json.dumps(out,indent=2,allow_nan=False))
        print('R70_RESULT',reason,d/'r70.json',flush=True)
    if not logs or logs[-1].get('end_reason')!='SURVEY_END' or not isinstance(report['geometry'],dict) or not report['geometry'].get('ok'):return save('INCOMPLETE_SURVEY')
    im=Image.open(B/'enkaz.pgm').convert('RGB')
    if im.size!=(640,640):return save('MAP_SIZE')
    occ=np.asarray(im)[::-1,:,0]!=254
    fit=out['fit']=align68(d,np.asarray(Image.open(B/'reference.pgm'))[::-1]!=254)
    print('FIT',fit,flush=True)
    ranks={};observations={}
    for e in logs:
        if e['manager_ack']['accepted'] and e['manager_ack']['decision']=='VERIFY' and e['source']=='R70_ONNX':
            ranks.setdefault(e['selected_track'],e['n'])
        for c in e['detections']:
            if c['track']!='?' and c['view'] in VIEWS:observations.setdefault(c['track'],[]).append(c)
    def to_map(xyz):return (reg.rotate(np.array([xyz[:2]]),fit['yaw'])[0]+fit['offset']).tolist()
    def median(k,field):
        points=[c[field] for c in observations.get(k,[]) if field in c]
        return np.median(points,axis=0).tolist() if len(points)>=2 else None
    avoid=[]
    for k in observations:
        for field in ('surface','warm_xyz'):
            xyz=median(k,field)
            if xyz is not None:avoid.append(to_map(xyz))
    for p in report['possible_pairs']:
        ids=[p['a'],p['b']]
        a,b=[median(k,'warm_xyz') for k in ids]
        row=dict(ids=ids,world_xyz=[a,b],selection=[ranks.get(k) for k in ids],status='REVIEW')
        out['candidates'].append(row)
        if a is not None and b is not None:
            delta=float(np.linalg.norm(np.subtract(a,b)))
            row['difference_m']=delta
            if delta<=.40 and None not in row['selection']:
                row.update(status='PAIRED',map_xy=to_map(np.mean([a,b],axis=0)))
                avoid.append(row['map_xy'])
        print('R70_PAIR',row,flush=True)
    pairs=out['candidates']
    if not fit['preview_ok'] or abs(fit['yaw'])>2 or np.linalg.norm(fit['offset'])>.3:return save('ALIGNMENT_REVIEW')
    if report['unresolved'] or not pairs:return save('PAIR_REVIEW')
    picks=[min((r for r in pairs if r['selection'][i] is not None),key=lambda r:r['selection'][i],default=None) for i in (0,1)]
    if not picks[0] or picks[0] is not picks[1] or picks[0]['status']!='PAIRED':return save('PRIORITY_REVIEW')
    if any(median(k,'surface') is None for k in observations):return save('DEPTH_REVIEW')
    start=list(map(float,(B/'origin.txt').read_text().split()))[:2]
    out['seed_xy']=start
    out['selected']=picks[0]['ids']
    from r70_replan import search
    extra=np.logical_or.reduce([np.asarray(Image.open(B/n))[::-1]!=254 for n in ['reference.pgm','test.pgm']])
    plan,_=search(occ,extra,start,picks[0]['map_xy'],avoid)
    if not plan:return save('NO_VIEWPOINT')
    out['plan']=plan
    draw=ImageDraw.Draw(im)
    def pixel(xy):return (int((xy[0]+16)*20),639-int((xy[1]+16)*20))
    if plan.get('points'):draw.line([pixel(p) for p in plan['points']],fill='#0077dd',width=4)
    for r in pairs:
        pos=r.get('map_xy') or to_map(median(r['ids'][0],'surface'))
        x,y=pixel(pos)
        color='orange' if r['status']=='REVIEW' else ('red' if r is picks[0] else 'green')
        draw.ellipse((x-6,y-6,x+6,y+6),fill=color)
        draw.text((x+8,y-7),r['ids'][0],fill=color)
    draw.text((10,10),'R70 SIMULATION / PREVIEW ONLY',fill='#0077dd')
    im.save(d/'preview.png')
    print('FIRST',out['selected'],'LENGTH_M',plan.get('length_m'))
    save(plan['status'])

def main(args):
    import base64,cv2,registration,geometry,scipy.ndimage
    if not (B/'vla_runtime.py').exists(): raise SystemExit('Önce cd ~/R70')
    sys.path.insert(0,str(B))
    os.environ.update(GZ_PARTITION='r70_'+secrets.token_hex(8),ROS_LOCALHOST_ONLY='1',
                      ROS_DOMAIN_ID=str(40+os.getpid()%55))
    os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    import run, vla_runtime as v
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    ar=B/'arzu_v10'
    sys.path[:0]=[str(ar),str(ar/'vla_bridge')]
    from perception_runtime import PerceptionRuntime
    from vla_mission_manager import Manager
    model=v.Runtime()
    v.language(args.command)
    perception=PerceptionRuntime(str(ar/'config.json'),sources=('ground','aerial'))
    d=B/'r70_runs'/secrets.token_hex(6)
    d.mkdir(parents=True)
    print('RUN',d,flush=True)
    world=run.prepare(B/'v2.sdf',d)
    (d/'bridge.yaml').unlink()
    subprocess.run(['gz','sdf','-k',str(world)],check=True,timeout=30)
    rclpy.init(args=[])
    manager=stationary(Manager)(str(d),d.name)
    buffers={x:{} for x in ('ground',*VIEWS)}
    receiver=rclpy.create_node('r70_frames')
    executor=SingleThreadedExecutor()
    executor.add_node(receiver)
    lock=threading.Lock()
    counts={x:dict.fromkeys(K,0) for x in buffers}
    errors=[]
    def spin():
        try: executor.spin()
        except Exception as e: errors.append(e)
    thread=threading.Thread(target=spin,daemon=True)
    cv=CvBridge()
    def receive(msg,x,k):
        t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if t<=0:return
        frame=cv.imgmsg_to_cv2(msg,'rgb8' if k=='rgb' else 'passthrough').copy()
        with lock:
            b=buffers[x]
            counts[x][k]+=1
            b.setdefault(t,{})[k]=frame
            while len(b)>(24 if x=='ground' else 6): del b[min(b)]
    topics={x:[] for x in buffers}
    for x in buffers:
        for k in K:
            topic=('/rescue_ugv/'+('camera' if k=='rgb' else k)) if x=='ground' else '/'+x+'/'+k
            topics[x].append(topic+'@sensor_msgs/msg/Image[gz.msgs.Image')
            receiver.create_subscription(Image,topic,lambda msg,x=x,k=k:receive(msg,x,k),10)
    if args.check:
        def check_command(action):
            return manager.apply_model(dict(raw_action=action,target_slots=[],selected_target=None))
        if not check_command('EXPLORE')['accepted'] or manager.view!='r50b':
            raise RuntimeError('VIEW_SWITCH_FAILED')
        manager.finish([])
        if any(check_command(k)['accepted'] for k in ('APPROACH','VERIFY','REPORT')):
            raise RuntimeError('UNEXPECTED_ACCEPT')
        manager.halt()
        if check_command('EXPLORE')['accepted']: raise RuntimeError('STOP_FAILED')
        print('R70_1_CHECK_OK • sensör akışı sınanmadı')
        executor.shutdown()
        receiver.destroy_node()
        manager.destroy_node()
        rclpy.shutdown()
        return
    if (B/'R70_STOP').exists(): raise SystemExit('R70_STOP mevcut. Başlatma engellendi.')
    display=panel()
    print('http://127.0.0.1:8767/   CTRL+C = STOP',flush=True)
    jobs={}
    def launch(name,*cmd):
        with (d/(name+'.log')).open('a') as log:
            jobs[name]=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    def stop_bridge(name):
        p=jobs.get(name)
        if p is None:return
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            try:os.killpg(p.pid,sig)
            except ProcessLookupError:break
            try:p.wait(timeout=1.5);break
            except subprocess.TimeoutExpired:pass
        if p.poll() is None:raise RuntimeError('BRIDGE_STOP_FAILED')
    def start_bridge(x):
        name='ground' if x=='ground' else 'air'
        stop_bridge(name)
        extra=[clock+'@rosgraph_msgs/msg/Clock[gz.msgs.Clock'] if x=='ground' else []
        remap=['-r',clock+':=/clock'] if extra else []
        with lock: buffers[x].clear()
        launch(name,'ros2','run','ros_gz_bridge','parameter_bridge',*topics[x],*extra,
               '--ros-args','-r','__node:=r70_'+name,*remap)
    def diagnostic(status,view,last):
        with lock:
            state={x:dict(received=counts[x].copy(),
                          latest={k:max((t for t,b in buffers[x].items() if k in b),default=None) for k in K},
                          full=max((t for t,b in buffers[x].items() if len(b)==3),default=None))
                   for x in ('ground',view)}
        data=dict(status=status,view=view,last=last,clock=manager.now_ns(),streams=state,motion_authorized=False)
        display.data=json.dumps(data).encode()
        with (d/'sync.jsonl').open('a') as f:print(json.dumps(data),file=f)
        print(status,view,state,flush=True)
        return state
    def picture(img,rows,view):
        out=cv2.cvtColor(img,cv2.COLOR_RGB2BGR)
        for c in rows:
            if c['view']==view:
                x,y,u,w=map(int,c['box'])
                cv2.rectangle(out,(x,y),(u,w),(50,220,230),2)
                cv2.putText(out,c['track'],(x,max(y,16)),0,.55,(50,220,230),2)
        return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',out)[1]).decode()
    try:
        launch('server','gz','sim','-s','-r',str(world))
        clock='/world/rescue_world_30x30/clock'
        thread.start()
        active=manager.view
        start_bridge('ground')
        start_bridge(active)
        print('R70 ACTIVE_VIEW',active,flush=True)
        if not args.no_gui: launch('gui','gz','sim','-g')
        last=n=0
        tracks=Tracks()
        masks={}
        views68={}
        probed=set()
        visited=set()
        dwell=empty=0
        waiting=time.monotonic()
        retries=0
        report_at=waiting+10
        retry_at=waiting+40
        with (d/'decisions.jsonl').open('w',buffering=1) as log:
            while rclpy.ok() and manager.state!='STOPPED':
                rclpy.spin_once(manager,timeout_sec=.1)
                if (B/'R70_STOP').exists() or manager.state=='STOPPED':break
                if errors:raise errors[0]
                if jobs['server'].poll() is not None: raise RuntimeError((d/'server.log').read_text()[-1000:])
                view=manager.view
                if active!=view:
                    start_bridge(view)
                    active=view
                    print('ACTIVE_VIEW',view,flush=True)
                now=manager.now_ns()
                with lock:
                    pair=select(buffers,view,last)
                    if pair:
                        gn,an=pair
                        g,a=buffers['ground'][gn],buffers[view][an]
                if not pair or now<=0 or not 0<=now-an<=2_000_000_000:
                    tick=time.monotonic()
                    if tick>=report_at:
                        diagnostic('SYNC_WAIT',view,last)
                        report_at=tick+10
                    if tick>=retry_at:
                        if retries>=2:
                            diagnostic('SYNC_STOP',view,last)
                            print('Günlükler',d,flush=True)
                            break
                        state=diagnostic('SYNC_RETRY',view,last)
                        ground=state['ground']['full']
                        air=state[view]['full']
                        bad_ground=not ground or ground<=last or now<=0 or now-ground>2_000_000_000
                        bad_air=not air or air<=last or now-air>2_000_000_000
                        if bad_ground or retries: start_bridge('ground')
                        if bad_air or not bad_ground or retries: start_bridge(view)
                        retries+=1
                        retry_at=time.monotonic()+25
                    continue
                rows=[]
                for src,x,t,raw in [('ground','ground',gn,g),('aerial',view,an,a)]:
                    res=perception.infer(src,t,**raw,sensor_stamps_ns={k:t for k in K})
                    rows.extend(candidates(res,x,t))
                measure(rows,g,a)
                project68(rows,a,view)
                views68[view]=(a['depth'],a['thermal'])
                masks[view]=a["thermal"]>30000
                if not (d/(view+'.jpg')).exists():
                    cv2.imwrite(str(d/(view+'.jpg')),cv2.cvtColor(a['rgb'],cv2.COLOR_RGB2BGR))
                    print('THERMAL',view,int(a['thermal'].max()),int(masks[view].sum()),flush=True)
                tracks.update(rows)
                prior=manager.pending and manager.pending['target_id']
                previous=tracks.complete(manager,rows)
                eligible=[c for c in tracks.eligible(rows) if c['view']==view]
                dwell+=1
                empty=0 if eligible else empty+1
                inp,slots=pack(v,g,a,gn,an,args.command,eligible)
                y,ms=model.infer(inp)
                pred=v.decision(y,slots,args.command,'R70_LIVE',ms)
                if len(slots)>=2 and view not in probed and pred['raw_action']=='VERIFY':
                    result=probe(v,model,inp,slots,args.command)
                    probed.add(view)
                    (d/(view+'_probe.json')).write_text(json.dumps(result,indent=2))
                    print('ORDER_TEST',view,'DISTINCT',result['distinct_rows'],'OF',len(slots),
                          'STABLE',result['stable'],'TRACKS',[t['track'] for t in result['trials']],
                          'SLOTS',[t['slot'] for t in result['trials']],flush=True)
                if (B/'R70_STOP').exists(): break
                rclpy.spin_once(manager,timeout_sec=0)
                if manager.state=='STOPPED' or (B/'R70_STOP').exists():break
                action=pred['raw_action']
                selected=pred['selected_target']
                source='R70_ONNX'
                request=pred
                end_reason=None
                # Bounded survey, no extra navigation or confirmation authority.
                if action!='STOP' and (dwell>=24 or empty>=3 or action=='EXPLORE'):
                    visited.add(view)
                    if len(visited)==len(VIEWS):
                        end_reason='VIEW_LIMIT' if dwell>=24 else 'SURVEY_END'
                        source='SURVEY_LIMIT'
                        request=dict(pred,raw_action='STOP',selected_target=None)
                    elif action!='EXPLORE':
                        source='SURVEY_LIMIT'
                        request=dict(pred,raw_action='EXPLORE',selected_target=None)
                ack=gate(manager,request,source)
                source=ack["source"]
                if ack['accepted'] and ack['decision']=='VERIFY':
                    tracks.count(selected)
                if ack['accepted'] and ack['decision']=='EXPLORE':
                    dwell=empty=0
                n+=1
                record=dict(n=n,view=view,gn=gn,an=an,previous_result=previous,
                            status=manager.state,model_action=pred['raw_action'],selected=pred['raw_target_slot'],
                            prior_track=prior,selected_track=selected and selected['track'],detections=rows,
                            source=source,end_reason=end_reason,box_repeated_tracks=sorted(tracks.repeated),
                            manager_ack=ack,slots=slots,ms=round(ms,2),motion_authorized=False)
                log.write(json.dumps(dict(record,model={k:v for k,v in pred.items() if k not in ('executed_action','hold_reason')}),ensure_ascii=False)+'\n')
                display.data=json.dumps(dict(record,g=picture(g['rgb'],rows,'ground'),
                                             a=picture(a['rgb'],rows,view))).encode()
                print('R70',n,view,'BOXES',len(rows),'ELIGIBLE',len(slots),
                      'PREV',prior,previous,'MODEL',action,'TRACK',record['selected_track'],
                      'MANAGER',source,ack['decision'],ack['accepted'],ack['reason'],flush=True)
                if end_reason:
                    print(end_reason,'BOX_REPEATED_TRACKS',sorted(tracks.repeated),flush=True)
                last=an
                retries=0
                report_at=time.monotonic()+8
                retry_at=time.monotonic()+18
        if n:
            summarize(d/"decisions.jsonl",masks)
            evidence(d)
            for name,(z,t) in views68.items():np.savez(d/(name+'.npz'),depth=z,thermal=t)
    finally:
        try:
            if rclpy.ok():manager.halt()
        finally:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
                for job in jobs.values():
                    try:os.killpg(job.pid,sig)
                    except ProcessLookupError:pass
                for job in jobs.values():
                    try:job.wait(timeout=2)
                    except subprocess.TimeoutExpired:pass
                if all(job.poll() is not None for job in jobs.values()):break
            executor.shutdown(timeout_sec=2)
            if thread.is_alive():thread.join(timeout=2)
            receiver.destroy_node()
            manager.destroy_node()
            if rclpy.ok():rclpy.shutdown()
            print('R70 END',d)
    if n:process68(d)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-gui',action='store_true')
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--pairs',type=Path)
    parser.add_argument('--audit',type=Path)
    parser.add_argument('--check',action='store_true')
    parser.set_defaults(command='Enkazı keşfet ve kazazede adaylarını incele.')
    args=parser.parse_args()
    if args.plan:process68(args.plan);sys.exit(0)
    if args.evidence:evidence(args.evidence);sys.exit(0)
    if args.pairs:summarize(args.pairs);sys.exit(0)
    if args.audit: audit(args.audit); sys.exit(0)
    try:main(args)
    except KeyboardInterrupt:pass
