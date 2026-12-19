"""R70 read-only local dashboard bridge. Run in the active sevde_* folder."""
import argparse,json,time,threading,re
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.request import build_opener,ProxyHandler
from urllib.parse import urlsplit
ROOT=Path.cwd()
def read(p):
    return json.loads(p.read_text(encoding='utf8')) if p.is_file() else {}
def fetch(port,path):
    try:
        with build_opener(ProxyHandler({})).open('http://127.0.0.1:%d/%s'%(port,path),timeout=.4) as r:
            return json.load(r)
    except (OSError,ValueError):return None

def payload(phase='OFFLINE',run_id=None,decision_id=None,action=None,target=None,ms=None,
            applied=None,source=None,accepted=None,reason=None,xy=None,pose=None,remaining=None,
            scores=None,visited=None,route=None,stamp=None):
    return dict(schema='rescue_vla_panel_v1',demo=False,phase=phase,run_id=run_id,
        decision_id=decision_id,model=dict(action=action,target_id=target,inference_ms=ms,
        sensor_stamp_ns=str(stamp) if stamp is not None else None,candidates=scores or []),
        mission=dict(action=applied,source=source,accepted=accepted,reason=reason),
        target_xy_m=xy,robot_pose=pose,remaining_m=remaining,route_xy_m=route or [],
        visited=visited,victim_confirmed=None,physical_motion_authorized=False)

def demo():
    q=payload('DRIVE','demo','demo-1','VERIFY','aerial-2',16.42,'NAVIGATE','CONTROLLER',
          True,None,[10.96,-2.38],[-1.2,3.4,0.12],12.6,
          [dict(target_id='aerial-2',logit=1.24)],0,[[-1.2,3.4],[10,-4]],11000000000)
    q['demo']=True
    return q

def scores(m):
    logits=m.get('target_logits',[]);mask=m.get('target_mask',[])
    return [dict(target_id=s.get('target_id'),logit=logits[i] if i<len(logits) and i<len(mask) and mask[i] else None)
            for s in m.get('target_slots',[]) for i in [s['slot']]]

def survey(s,root):
    if 'n' not in s:return payload('SURVEY',reason=s.get('status'))
    ack=s['manager_ack'];stamp=s['an']
    for path in sorted((root/'r70_runs').glob('*/decisions.jsonl'),key=lambda p:p.stat().st_mtime_ns,reverse=True)[:1]:
        lines=path.read_text().splitlines()
        if len(lines)<s['n']:continue
        row=json.loads(lines[s['n']-1])
        if (row['an'],row['gn'],row['model_action'],row['selected_track'])!=(stamp,s['gn'],s['model_action'],s['selected_track']):continue
        if row['manager_ack']!=ack:continue
        run=path.parent.name
        return payload('SURVEY',run,run+'-'+str(s['n']),s['model_action'],s['selected_track'],s['ms'],
                       ack['decision'] if ack['accepted'] else 'HOLD',ack['source'],ack['accepted'],
                       ack.get('reason'),scores=scores(row['model']),stamp=stamp)
    return payload('SURVEY',reason='WAIT_FOR_MATCHING_LOG')

def driving(s,root):
    phase=s['phase']
    if not phase.startswith('GAZEBO '):return payload('DRIVE',reason=phase)
    key=phase.split(' ',1)[1]
    paths=list((root/'r70_drives').glob('*/visit_*/decision.json'))
    if not paths:return payload('DRIVE',reason='WAIT_FOR_DECISION')
    v=max(paths,key=lambda p:p.stat().st_mtime_ns).parent
    a=read(v/'decision.json');leg=read(v/'drive.json');m=a['model']
    if not leg or leg['selected'][0]!=key or (m.get('selected_target') or {}).get('track')!=key:
        return payload('DRIVE',reason='WAIT_FOR_MATCHING_PLAN')
    run=v.parent.name
    visits=read(v.parent/'result.json').get('visits',[])
    # The drive panel also updates while stationary. This field denotes task, not speed.
    return payload('DRIVE',run,run+'-'+v.name,m['raw_action'],key,round(m['inference_ms'],3),
            'NAVIGATE','CONTROLLER',True,None,leg['target'],s.get('pose'),s.get('remaining_m'),
            scores(m),len(visits),leg['corners'],a['aerial_ns'])

def sample(root):
    a=fetch(8767,'data');b=fetch(8769,'state')
    if a is not None and b is not None:return payload(reason='MULTIPLE_PANELS')
    if a is not None:return survey(a,root)
    if b is not None:return driving(b,root)
    return payload(reason='NO_ACTIVE_PANEL')

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--demo',action='store_true')
    args=cli.parse_args()
    if not args.demo and not (ROOT/'start70.py').exists():cli.error('Run from the current R70/sevde_* folder')
    class Handler(BaseHTTPRequestHandler):
        body=b'{}'
        def log_message(self,*args):pass
        def do_GET(self):
            if self.path!='/api/v1/vla':self.send_error(404);return
            body=Handler.body
            self.send_response(200)
            origin=self.headers.get('Origin','')
            if re.fullmatch(r'https?://(localhost|127\.0\.0\.1)(:[0-9]+)?',origin):
                self.send_header('Access-Control-Allow-Origin',origin)
                self.send_header('Vary','Origin')
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
    def update():
        try:
            row=demo() if args.demo else sample(ROOT)
            row['sampled_at_ms']=int(time.time()*1000)
            Handler.body=json.dumps(row,allow_nan=False).encode()
        except Exception as e:
            Handler.body=json.dumps(payload(reason='READ_ERROR_'+type(e).__name__)).encode()
    update()
    server=ThreadingHTTPServer(('127.0.0.1',8770),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print('DEMO' if args.demo else 'R70','http://127.0.0.1:8770/api/v1/vla',flush=True)
    try:
        while True:time.sleep(.5);update()
    except KeyboardInterrupt:server.shutdown()
if __name__=='__main__':main()
