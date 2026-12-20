import http.client, json, os, tempfile, threading, unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
import sahra_web_panel as web
from sahra_komut import Console

class NativeStub(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send_data(self,data,mime):
        self.send_response(200);self.send_header('Content-Type',mime);self.end_headers();self.wfile.write(data)
    def do_GET(self):self.send_data(b'{"native":true}','application/json')

class Web(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'SAHRA_COMMAND_SOCKET':str(self.root/'cmd.sock'),'SAHRA_TERMINAL_INPUT':'0'})
        self.env.start()
        (self.root/'result.json').write_text(json.dumps(dict(status='IDLE',candidate_status={'S75-001':'PENDING'},visits=[])))
        self.console=Console(self.root/'STOP',self.root)
        self.html=self.root/'panel.html';self.html.write_text('<html><header>SALT OKUNUR</header><main>Native telemetri</main></body></html>')
        controls=Path(__file__).with_name('sahra_controls.html')
        self.server=ThreadingHTTPServer(('127.0.0.1',0),web.handler_class(NativeStub,self.html,controls))
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.host=f'127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.console.close();self.env.stop();self.temp.cleanup()
    def request(self,method,path,body=None,headers=None):
        connection=http.client.HTTPConnection(self.host,timeout=5)
        connection.request(method,path,body=body,headers=headers or {})
        r=connection.getresponse();result=(r.status,r.read().decode());connection.close();return result
    def command(self,text,**overrides):
        h={'Content-Type':'application/json','Origin':'http://'+self.host,'X-Sahra-Token':web.TOKEN};h.update(overrides)
        return self.request('POST','/api/sahra/command',json.dumps({'command':text}),h)
    def test_preserves_panel(self):
        code,html=self.request('GET','/')
        self.assertEqual(code,200);self.assertIn('Native telemetri',html);self.assertIn('Türkçe komut konsolu',html)
        self.assertIn(web.TOKEN,html);self.assertNotIn('__SAHRA_TOKEN__',html)
        self.assertEqual(self.request('GET','/api/live')[0],200)
    def test_status_and_move_queue(self):
        code,s=self.request('GET','/api/sahra/state')
        self.assertEqual(code,200);self.assertTrue(json.loads(s)['ready'])
        code,s=self.command('sağa 30 derece dön')
        self.assertEqual(code,200);self.assertTrue(json.loads(s)['accepted'])
        self.assertEqual(self.command('sola dön')[0],409)
        job=self.console.q.get_nowait();self.assertEqual(job[0],'spin');self.assertLess(job[1],0)
        self.console.done()
        self.assertFalse(json.loads(self.request('GET','/api/sahra/state')[1])['busy'])
        self.assertEqual(self.command('ileri 0,3 metre git')[0],200)
    def test_pause_resume_and_stop(self):
        self.assertEqual(self.command('görevi duraklat')[0],200)
        self.assertEqual(self.command('ileri git')[0],409)
        self.assertEqual(self.command('göreve devam et')[0],200)
        self.assertEqual(self.command('dur')[0],200)
        self.assertTrue((self.root/'STOP').exists())
        self.assertEqual(self.command('ileri git')[0],409)
    def test_security(self):
        self.assertEqual(self.command('ileri git',Origin='http://evil.example')[0],403)
        self.assertEqual(self.command('ileri git',**{'X-Sahra-Token':'wrong'})[0],403)
        self.assertEqual(self.command('ileri git',Host='evil.example')[0],403)
        self.assertTrue(self.console.q.empty())
    def test_reports_no_motion(self):
        code,result=self.command('kaç kazazede bulundu?')
        self.assertEqual(code,200);self.assertEqual(json.loads(result)['event']['count'],0)
        self.assertEqual(self.command('kazazedelerin konumlarını göster')[0],200)
        self.assertEqual(self.command('geri git')[0],409)
        self.assertTrue(self.console.q.empty())
if __name__=='__main__':unittest.main(verbosity=2)
