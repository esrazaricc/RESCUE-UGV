"""Local-only adapter for Sevde's original panel. No ROS motion publisher."""
import json, os, secrets, socket, sys, hmac
from pathlib import Path

BASE=Path(__file__).resolve().parent
PANEL=BASE/'SAHRA_SEVDE_PANEL_V2'
TOKEN=secrets.token_urlsafe(32)

def ipc(payload):
    path=os.getenv('SAHRA_COMMAND_SOCKET')
    if not path:raise OSError('COMMAND_SOCKET_NOT_CONFIGURED')
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(4)
        client.connect(path)
        client.sendall(json.dumps(payload,ensure_ascii=False).encode()+b'\n')
        with client.makefile('rb') as stream:
            raw=stream.readline(262145)
        if not raw.endswith(b'\n') or len(raw)>262144:raise OSError('INVALID_RESPONSE')
        return json.loads(raw)

def augment(original,controls,token):
    if original.count('</header>')!=1 or original.count('</body>')!=1:
        raise ValueError('UNRECOGNIZED_PANEL_LAYOUT')
    original=original.replace('SALT OKUNUR','SİMÜLASYON KOMUT MODU',1)
    controls=controls.replace('__SAHRA_TOKEN__',token)
    return original.replace('</header>','</header>\n'+controls,1)

def handler_class(native,html_path=PANEL/'panel.html',controls_path=BASE/'sahra_controls.html'):
    class Handler(native):
        def local_host(self):
            port=self.server.server_port
            return self.headers.get('Host','') in (f'127.0.0.1:{port}',f'localhost:{port}')
        def json_reply(self,obj,status=200):
            data=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            if not self.local_host():return self.send_error(403)
            route=self.path.split('?',1)[0]
            if route=='/':
                try:page=augment(html_path.read_text(encoding='utf-8'),controls_path.read_text(encoding='utf-8'),TOKEN)
                except (OSError,ValueError):return self.send_error(500,'Panel layout unavailable')
                return self.send_data(page.encode(),'text/html; charset=utf-8')
            if route=='/api/sahra/state':
                try:return self.json_reply(ipc({'op':'status'}))
                except (OSError,ValueError):return self.json_reply(dict(ready=False,message='KOMUT_KATMANI_BEKLENIYOR'),503)
            return super().do_GET()

        def do_POST(self):
            if self.path!='/api/sahra/command':return self.send_error(404)
            if not self.local_host():return self.send_error(403)
            if self.headers.get('Origin')!='http://'+self.headers['Host']:return self.send_error(403)
            if not hmac.compare_digest(self.headers.get('X-Sahra-Token',''),TOKEN):return self.send_error(403)
            if self.headers.get('Content-Type','').split(';')[0].strip()!='application/json':return self.send_error(415)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2048:raise ValueError()
                self.connection.settimeout(3)
                data=json.loads(self.rfile.read(size))
                command=data.get('command') if isinstance(data,dict) else None
                if not isinstance(command,str) or not command.strip() or len(command)>256:raise ValueError()
            except (ValueError,OSError):return self.json_reply(dict(accepted=False,message='INVALID_COMMAND'),400)
            try:reply=ipc({'op':'command','command':command})
            except (OSError,ValueError):return self.json_reply(dict(accepted=False,message='KOMUT_KATMANI_ERISILEMEDI'),503)
            return self.json_reply(reply,200 if reply.get('accepted') else 409)
    return Handler

def main():
    if not os.getenv('SAHRA_COMMAND_SOCKET'):raise RuntimeError('START_WITH_KOMUT_BASLAT')
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    sys.path.insert(0,str(PANEL))
    import panel
    panel.Handler=handler_class(panel.Handler)
    print('SAHRA_WEB_PANEL: local simulation commands enabled; telemetry unchanged',flush=True)
    panel.main()

if __name__=='__main__':main()
