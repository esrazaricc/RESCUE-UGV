from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import re,sys

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/':
            f=Path(__file__).with_name('panel.html')
            mime='text/html; charset=utf-8'
        elif re.fullmatch(r'/(result\.json|victim_0[123]/(rgb|thermal|depth)\.png)',self.path):
            f=root/self.path[1:]
            if not f.resolve().is_relative_to(root):return self.send_error(403)
            mime='application/json' if f.suffix=='.json' else 'image/png'
        else:return self.send_error(404)
        try:b=f.read_bytes()
        except OSError:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def log_message(self,*args):pass

if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as srv:
        (root/'panel.url').write_text('http://127.0.0.1:'+str(srv.server_port))
        srv.serve_forever()
