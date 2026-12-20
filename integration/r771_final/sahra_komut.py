"""Turkce command adapter, simulation only; no ROS velocity publisher."""
import json, math, re, unicodedata, threading, queue, sys, time, os, socketserver
from collections import deque
from pathlib import Path

def parse_v1(text):
    s = unicodedata.normalize("NFC", text.strip()).lower().replace("i\u0307","i")
    s = " ".join(s.translate(str.maketrans("çğıöşü","cgiosu")).strip(" .!").split())
    if s in ("dur","stop","cik","kapat"): return ("stop",0.)
    if s in ("durum","yardim"): return (s,0.)
    if s in ("onunu incele","cevreyi incele"):return ("inspect",0.)
    if s=="kazazedeyi dogrula":return ("verify",0.)
    if s=="kazazedeye yaklas ve dur":return ("single",0.)
    if s in ("tum kazazedeleri ara","otonom arama baslat"):return ("all",0.)
    m=re.fullmatch(r"(saga|sola)(?: ([0-9]{1,2}) derece)? don",s)
    if m:
        deg=int(m[2] or 90)
        if 15<=deg<=90: return ("spin", math.radians(deg)*(1 if m[1]=="sola" else -1))
    m=re.fullmatch(r"ileri(?: ([0-9]+(?:[.,][0-9]+)?) (?:m|metre))?(?: git| ilerle)?",s)
    if m:
        d=float((m[1] or "0.5").replace(",","."))
        if .1<=d<=.5: return ("forward",d)
    raise ValueError("Desteklenmeyen komut veya sınır dışında. Hareket yok.")

def norm(text):
    return " ".join(unicodedata.normalize("NFC",text.strip()).lower().replace("i\u0307","i").translate(str.maketrans("çğıöşü","cgiosu")).strip(" .!?").split())

def parse(text):
    x=norm(text)
    special={
        "etrafini 360 derece tara":"panorama","etrafini tara":"panorama",
        "onundeki engelden uzaklas":"escape","guvenli yonde ilerle":"safe_forward",
        "en yakin kazazedeye git":"nearest","gordugun kazazedeye yaklas":"visible",
        "gorevi duraklat":"pause","goreve devam et":"resume",
        "kac kazazede bulundu":"count","kazazedelerin konumlarini goster":"positions",
        "180 derece don":"halfturn","geri git":"reverse",
        "sag tarafi incele":"right_view","sol tarafi incele":"left_view",
        "alternatif rota bul":"plan_only",
    }
    if x=="ileri git ve dur":return "forward",.5
    if x in ("kazazedelerin konumu","kazazedelerin konumlari"):return "positions",0.
    if x in special:return special[x],0.
    if x=="saga don ve ileri git":return "sequence",0.
    if x=="sola don ve ileri git":return "sequence_left",0.
    if x=="onunu tara":return "inspect",0.
    if x=="kazazedeye yaklas":return "single",0.
    m=re.fullmatch(r"ileri ([0-9]+(?:[.,][0-9]+)?) (?:m|metre)(?: git| ilerle)?",x) or re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?) (?:m|metre) ileri git",x)
    if m:
        d=float(m[1].replace(",","."))
        if .1<=d<=.5:return "forward",d
        if .5<d<=2.:return "long_forward",d
    return parse_v1(text)

def motion_steps(k,v):
    q=math.pi/2
    if k=="sequence":return [("spin",-q),("forward",.5)]
    if k=="sequence_left":return [("spin",q),("forward",.5)]
    if k=="halfturn":return [("spin",q),("spin",q)]
    if k=="right_view":return [("spin",-q),("observe",0.)]
    if k=="left_view":return [("spin",q),("observe",0.)]
    if k=="panorama":return [("observe",0.)]+[x for _ in range(4) for x in [("spin",q),("observe",0.)]]
    if k=="long_forward":
        count=math.ceil(v/.5)
        return [("forward",v/count)]*count
    return [(k,v)]


HELP = """Komutlar:
  sağa/sola dön [örnek: sağa 30 derece dön] | 180 derece dön
  ileri git | ileri 0,3 metre git | 2 metre ileri git
  sağa/sola dön ve ileri git | önünü incele | önünü tara
  sağ/sol tarafı incele | etrafını 360 derece tara
  güvenli yönde ilerle | önündeki engelden uzaklaş | alternatif rota bul
  kazazedeyi doğrula | kazazedeye yaklaş ve dur | kazazedeye yaklaş
  en yakın kazazedeye git | gördüğün kazazedeye yaklaş | tüm kazazedeleri ara
  kaç kazazede bulundu? | kazazedelerin konumlarını göster | durum
  görevi duraklat (güvenli adım/ziyaret sonu) | göreve devam et
  dur / çık (görevi sonlandırır) | geri git (kilitli) | yardım"""

class Console:
    """One serial command queue, shared by local HTTP bridge and optional terminal."""
    def __init__(self, stop, out):
        self.stop=stop; self.out=out; self.q=queue.Queue(maxsize=1)
        self.lock=threading.Lock(); self.busy=False; self.paused=False
        self.closed=threading.Event(); self.log_lock=threading.Lock()
        self.events=deque(maxlen=12); self.server=None
        self.terminal=not os.getenv('SAHRA_COMMAND_SOCKET') or os.getenv('SAHRA_TERMINAL_INPUT')=='1'
        path=os.getenv('SAHRA_COMMAND_SOCKET')
        if path:
            self.start_socket(path)
            print('SAHRA_WEB_COMMAND_READY',flush=True)
        if self.terminal:
            print(HELP,flush=True)
            threading.Thread(target=self.reader,daemon=True).start()

    def log(self,kind,**kw):
        row=dict(kind=kind,wall=time.time(),physical_motion_authorized=False,**kw)
        with self.log_lock:
            with (self.out/'sahra_commands.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            self.events.append(row)
            print('SAHRA_'+kind,json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
        return row

    def result(self):
        try:return json.loads((self.out/'result.json').read_text())
        except (OSError,ValueError):return {}

    def snapshot(self):
        with self.lock:
            busy,paused=self.busy,self.paused
        with self.log_lock:
            events=list(self.events)
        r=self.result()
        verified=[dict(target_id=v['target_id'],map_xy=v['map_xy']) for v in r.get('visits',[]) if v.get('victim_confirmed') and v.get('evidence77',{}).get('sim_verified')]
        # Keep response small: route previews and evidence remain in the JSONL file.
        keys=('kind','wall','command','action','reason','state','stop_confirmed','current_verified','count','reported_ids','confirmed','target_id','mode','eligible','requested','pose','goal','boundary','busy','pause_requested','last_pose','confirmed_count','report_added')
        return dict(ready=not self.closed.is_set() and not self.stop.exists(),busy=busy,
                    pause_requested=paused,stopping=self.stop.exists(),state=r.get('status','STARTING'),
                    confirmed_count=len(verified),confirmed=verified,candidate_status=r.get('candidate_status',{}),
                    events=[{k:e[k] for k in keys if k in e} for e in events],physical_motion_authorized=False)

    def submit(self,line,source='terminal'):
        def respond(ok,kind,**kw):
            row=self.log(kind,source=source,**kw)
            return dict(accepted=ok,kind=kind,message=kw.get('reason',kind),event=row,physical_motion_authorized=False)
        if not isinstance(line,str) or not line.strip() or len(line)>256:
            return respond(False,'REJECT',reason='INVALID_COMMAND')
        try:key,value=parse(line)
        except ValueError as exc:return respond(False,'REJECT',command=line,reason=str(exc))
        if self.closed.is_set() or self.stop.exists():
            return respond(False,'REJECT',command=line,reason='SESSION_STOPPING')
        if key=='stop':
            self.stop.touch()
            return respond(True,'STOP_REQUEST',command=line)
        if key=='yardim':return dict(accepted=True,kind='HELP',message=HELP,physical_motion_authorized=False)
        if key in ('durum','count','positions'):
            r=self.snapshot()
            if key=='count':return respond(True,'COUNT',count=r['confirmed_count'],reported_ids=[v['target_id'] for v in r['confirmed']])
            if key=='positions':return respond(True,'POSITIONS',frame='map',confirmed=r['confirmed'])
            return respond(True,'STATUS',state=r['state'],last_pose=self.result().get('last_pose'),busy=r['busy'],pause_requested=r['pause_requested'],confirmed_count=r['confirmed_count'])
        with self.lock:
            if self.closed.is_set() or self.stop.exists():
                return respond(False,'REJECT',command=line,reason='SESSION_STOPPING')
            if key=='pause':
                self.paused=True
                return respond(True,'PAUSE_REQUEST',boundary='STEP_OR_VISIT_END')
            if key=='resume':
                self.paused=False
                return respond(True,'RESUME')
            if key=='reverse':return respond(False,'REJECT',command=line,reason='REVERSE_LOCKED')
            if self.busy or self.paused:return respond(False,'REJECT',command=line,reason='BUSY_OR_PAUSED')
            self.busy=True
            # Log before waking the main thread, so completion never precedes submission.
            reply=respond(True,'COMMAND',command=line,action=key)
            self.q.put_nowait((key,value,line))
            return reply

    def start_socket(self,path):
        owner=self
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(2)
                try:
                    raw=self.rfile.readline(4097)
                    if len(raw)>4096 or not raw.endswith(b'\n'):return
                    obj=json.loads(raw)
                    if not isinstance(obj,dict):return
                    if obj.get('op')=='status':reply=owner.snapshot()
                    elif obj.get('op')=='command':reply=owner.submit(obj.get('command'),source='web')
                    else:reply=dict(accepted=False,message='INVALID_REQUEST')
                    self.wfile.write(json.dumps(reply,ensure_ascii=False,allow_nan=False).encode()+b'\n')
                except (OSError,ValueError,TypeError):return
        self.server=socketserver.UnixStreamServer(path,Handler)
        os.chmod(path,0o600)
        threading.Thread(target=self.server.serve_forever,daemon=True).start()

    def close(self):
        self.closed.set()
        if self.server:
            path=self.server.server_address
            self.server.shutdown();self.server.server_close()
            try:os.unlink(path)
            except FileNotFoundError:pass

    def reader(self):
        try:
            while not self.closed.is_set():
                try:line=input('Komut > ')
                except (EOFError,OSError,KeyboardInterrupt):
                    if not self.server:self.stop.touch()
                    return
                reply=self.submit(line)
                if reply.get('kind')=='HELP':print(HELP,flush=True)
                if reply.get('kind')=='STOP_REQUEST':return
        finally:
            if not self.closed.is_set() and not self.server:self.stop.touch()

    def done(self):
        with self.lock:
            if self.q.empty():
                was_busy=self.busy; self.busy=False
                if was_busy and self.terminal:print('Komut > ',end='',flush=True)

    def boundary(self,zero,spin):
        announced=False
        while not self.stop.exists():
            with self.lock: paused=self.paused
            if not paused:return True
            if not announced:self.log('PAUSED');announced=True
            zero();spin()
        return False

    def next(self,zero,spin):
        while not self.stop.exists():
            zero();spin()
            if not self.boundary(zero,spin):return None
            try:return self.q.get_nowait()
            except queue.Empty:pass
        return None
