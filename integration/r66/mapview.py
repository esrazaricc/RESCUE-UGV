from pathlib import Path
import json,numpy as np
B=Path(__file__).resolve().parent
p=json.loads((B/'plan.json').read_text());d=json.loads((B/'targets.json').read_text())
a=np.frombuffer((B/'test.pgm').read_bytes().split(b'\n',3)[-1],dtype='uint8').reshape(640,640)==0
s='<path fill="#c4d2d5" d="'
for i,row in enumerate(a):
 x=np.flatnonzero(np.diff(np.r_[False,row,False]))
 for j,k in x.reshape(-1,2):s+=f'M{j} {i}h{k-j}v1H{j}Z'
s+='"/>'
def xy(t):return (320+t[0]*20,320-t[1]*20)
def dot(t,c,name):
 x,y=xy(t)
 return f'<circle cx="{x}" cy="{y}" r="7" fill="{c}" stroke="white" stroke-width="2"/><text x="{x}" y="{y-12}" text-anchor="middle" font-size="13" font-weight="bold" stroke="white" stroke-width="4" paint-order="stroke">{name}</text>'
buttons=''
for i,(leg,c) in enumerate(zip(p['legs'],['#006f74','#405cbb','#9356a2','#b4470b'])):
 k=leg['target'];points=' '.join('%.2f,%.2f'%xy(t) for t in leg['points'])
 x,y=xy(leg['points'][-1]);u,v=xy(d['aerial'][k])
 s+=f'<g id="l{i}"><polyline stroke-linejoin="round" stroke="{c}" stroke-width="4" fill="none" points="{points}"/><path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="2" stroke-dasharray="4 4"/>'+dot(leg['points'][-1],c,str(i+1))+dot(d['aerial'][k],'#182b40',k)+'</g>'
 buttons+=f'<button style="border-color:{c}" onclick="show({i})">{i+1} · {k}　{leg["length_m"]:.2f} m</button>'
s+=dot(d['start'],'#182b40','Başlangıç')
(B/'R64_rota.html').write_text('''<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>R64 • V001–V004</title><style>body{font:16px/1.5 system-ui;color:#182b40;max-width:840px;margin:22px auto;padding:0 15px}svg{display:block;margin:auto;max-width:650px;background:#f6f9fa}button{cursor:pointer;border:none;border-bottom:4px solid;background:#eff4f6;padding:10px;margin:3px;color:inherit}h1{margin:5px 0}small{color:#006f74}</style><small>RESCUE UGV　/　R64　/　ÇEVRİMDIŞI PLAN</small><h1>4 gözlem noktası · 69,16 m</h1><p>Bir etabı seçerek izleyebilirsin. Numaralar duruş noktalarını, kesikli çizgiler bakış yönünü gösterir. Gri alanlar planlama haritasındaki engeller ve çevresindeki paydır.</p><button onclick="show(-1)">Tümü</button>'''+buttons+'<svg viewBox="0 0 640 640" width="100%">'+s+'''</svg><p>Başlangıca dönüş yok. Güzergâh 24 sıranın en kısa hesaplanan adayıdır. Gazebo sürüşü ve görüş doğrulaması yapılmadı.</p><script>function show(i){for(let j=0;j<4;j++)document.getElementById('l'+j).style.opacity=(i<0||i==j)?1:.1}</script></html>''')
