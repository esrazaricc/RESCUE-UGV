"""Read-only VLA dataset collection and human review; no ROS motion interfaces."""
import argparse, base64, hashlib, html, json, sys, time
from pathlib import Path

ROOT=Path.home()/'rescue_ugv'
DEFAULT=Path('/mnt/c/Users/Esra/Downloads/VLA_VERI_V2')

def load(path): return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def add(out, rows, image, state, world, family, source, old_label=None, skew=None):
    import numpy as np
    state=np.asarray(state,dtype=np.float32).reshape(-1)
    if state.shape!=(35,) or not np.isfinite(state).all(): raise ValueError('STATE_SCHEMA')
    if not world.strip() or not family.strip(): raise ValueError('WORLD_FAMILY_REQUIRED')
    # Preserve exact image bytes; don't count duplicate frames as new observations.
    sha=hashlib.sha256(image).hexdigest()
    if any(r['image_sha256']==sha for r in rows):
        print('DUPLICATE_IMAGE_SKIPPED',sha[:12]); return False
    ident=hashlib.sha256((world+'\0'+family+'\0'+sha).encode()).hexdigest()[:20]
    ext='.png' if image.startswith(b'\x89PNG\r\n\x1a\n') else '.jpg' if image.startswith(b'\xff\xd8') else None
    if ext is None: raise ValueError('UNSUPPORTED_IMAGE_FORMAT')
    rel='rgb/'+ident+ext
    (out/'rgb').mkdir(exist_ok=True); (out/rel).write_bytes(image)
    rows.append(dict(id=ident,world=world,scene_family=family,image=rel,image_sha256=sha,state=state.tolist(),source=source,legacy_candidate_label=old_label,receive_skew_ms=skew,reviewed=False))
    dump(out/'manifest.json',rows); return True

def import_existing(out,rows,world):
    import torch
    import rescue_vla_v4_egitim as base
    import rescue_vla_v4_prototip_egitim as proto
    old,_,_=proto.select_candidates()
    if not old: raise ValueError('NO_LEGACY_CANDIDATES')
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent=base.make_model(); data=base.prepare_features(parent,old,dev)
    states=data['states'].detach().cpu().numpy()
    if states.shape!=(len(old),35): raise ValueError('LEGACY_STATE_SCHEMA')
    n=0
    for r,s in zip(old,states):
        n+=add(out,rows,Path(r['image']).read_bytes(),s,world,str(r['scene_family']),'legacy_candidate',str(r['target_action']))
    print('IMPORTED',n,'of',len(old))

def capture(out,rows,world,family):
    import cv2
    import rescue_vla_v4_veri_kaydet as cap
    import rescue_vla_v4_tek_politika as v4
    old=cap.Snapshot.fresh
    def fresh(self):
        if not old(self): return False
        a=[self.seen_at.get(k) for k in ('camera','scan','odom')]
        return None not in a and (max(a)-min(a))*1000<=79.9
    cap.Snapshot.fresh=fresh
    try: snap=cap.get_snapshot(60)
    finally: cap.Snapshot.fresh=old
    skew=float(snap['receive_skew_ms'])
    if not 0<=skew<=80: raise ValueError('SENSOR_RECEIVE_SKEW')
    state=v4.build_live_state(snap).detach().cpu().numpy()
    ok, buf=cv2.imencode('.png',snap['frame'])
    if not ok: raise RuntimeError('IMAGE_ENCODE')
    n=add(out,rows,buf.tobytes(),state,world,family,'live_user_stationary',skew=skew)
    print('LIVE_CAPTURE_ADDED',n,'receive_skew_ms',skew,'NO_MOTION')

def review(out,rows,prior=None):
    old={r['id']:r for r in (prior or [])}
    items=[]
    for r in rows:
        image=(out/r['image']).read_bytes(); mime='image/png' if r['image'].endswith('.png') else 'image/jpeg'
        items.append(dict(id=r['id'],world=r['world'],family=r['scene_family'],source=r['source'],img=f'data:{mime};base64,'+base64.b64encode(image).decode(),prior=old.get(r['id'],{})))
    payload=json.dumps(items,ensure_ascii=True).replace('<','\\u003c')
    page='''<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RESCUE VLA Veri Etiketleme</title><style>
body{font:16px system-ui;background:#f2f4f7;color:#182230;max-width:1100px;margin:24px auto;padding:0 16px}h1{font-size:28px}.intro{background:white;padding:16px;border-radius:10px}article{display:grid;grid-template-columns:minmax(240px,1fr) minmax(280px,1fr);gap:18px;padding:18px;margin:14px 0;background:white;border:1px solid #ddd;border-radius:10px}img{width:100%;object-fit:contain;background:#ddd;max-height:340px}label{display:block;margin:9px 0}select,textarea,button{font:inherit;padding:8px;max-width:100%}textarea{box-sizing:border-box;width:100%;min-height:50px}button{background:#174d85;color:white;border:0;border-radius:6px;cursor:pointer}small{overflow-wrap:anywhere}footer{position:sticky;bottom:0;background:#e3e8ed;padding:12px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}@media(max-width:650px){article{grid-template-columns:1fr}}</style>
<h1>RESCUE — VLA insan etiketleri</h1><div class="intro">Her görüntüyü incele. Yalnızca gerçekten görülen kazazedeyi işaretle; görünmüyorsa "Görünmüyor", şüphedeysen "Belirsiz" seç. Keşif ve yaklaşma için görsel göreve uygun <b>aday eylemi</b> etiketle; güvenlik veya hareket onayı değildir. Kazazede görünmüyorsa yaklaşma için "Uygulanamaz" seç; yeterli bilgi yoksa "Belirsiz". Eski model etiketleri gizlenmiştir. Etiketleri kaydet düğmesi JSON indirir. Sayfayı kapatmadan kaydet.</div><main id="cards"></main><footer><span id="count"></span><button id="save">Etiketleri JSON olarak kaydet</button></footer><script>
const items=__PAYLOAD__;
const opts={victim:[['','Seç'],['none','Görünmüyor'],['left','Solda'],['center','Ortada'],['right','Sağda'],['multiple','Birden fazla'],['uncertain','Belirsiz']],search:[['','Seç'],['ILERI','İleri'],['SOLA','Sola'],['SAGA','Sağa'],['GOZLEMLE','Gözlemle'],['DUR','Dur'],['uncertain','Belirsiz']],approach:[['','Seç'],['ILERI','İleri'],['SOLA','Sola'],['SAGA','Sağa'],['GOZLEMLE','Gözlemle'],['DUR','Dur'],['na','Uygulanamaz'],['uncertain','Belirsiz']]};
function make(tag,text){let e=document.createElement(tag);if(text)e.textContent=text;return e}const cards=document.querySelector('#cards');const controls=[];
for(const [i,r] of items.entries()){let a=make('article'),left=make('div'),right=make('div'),im=make('img');im.src=r.img;im.alt='RGB '+r.id;left.append(make('h3',`${i+1}. ${r.world}`),im,make('small',r.family+' | '+r.source+' | '+r.id));let c={id:r.id};for(const [key,title] of [['victim','Kazazede görüntüde nerede?'],['search','Talimat: Kazazedeyi ara.'],['approach','Talimat: Görünen kazazedeye yaklaş.']]){let l=make('label',title+' '),s=make('select');for(const [v,t] of opts[key]){let o=make('option',t);o.value=v;s.append(o)}s.value=r.prior[key]||'';l.append(s);right.append(l);c[key]=s}let l=make('label','Görsel gerekçe / şüphe (isteğe bağlı)'),t=make('textarea');t.value=r.prior.note||'';l.append(t);right.append(l);c.note=t;controls.push(c);a.append(left,right);cards.append(a)}
function results(){return controls.map(c=>({id:c.id,victim:c.victim.value,search:c.search.value,approach:c.approach.value,note:c.note.value}));}function valid(r){return r.victim&&r.search&&r.approach&&(!['none','uncertain'].includes(r.victim)||['na','uncertain'].includes(r.approach));}function update(){const a=results();document.querySelector('#count').textContent=a.filter(valid).length+' / '+a.length+' tutarlı etiket';}cards.addEventListener('change',update);update();document.querySelector('#save').onclick=()=>{const a=results();const blob=new Blob([JSON.stringify({schema:'rescue_human_review_v1',labels:a},null,2)],{type:'application/json'});const u=URL.createObjectURL(blob);let link=make('a');link.href=u;link.download='VLA_INSAN_ETIKETLERI.json';link.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
</script></html>'''.replace('__PAYLOAD__',payload)
    (out/'ETIKETLE.html').write_text(page,encoding='utf-8')
    print('REVIEW_HTML',out/'ETIKETLE.html','OBSERVATIONS',len(rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--import-existing',action='store_true');p.add_argument('--capture',action='store_true');p.add_argument('--world');p.add_argument('--family');p.add_argument('--labels',type=Path);a=p.parse_args()
    if (a.import_existing or a.capture) and not a.world: p.error('--world required; use actual world name')
    if a.capture and not a.family: p.error('--family required; nearby poses from same scene share a family')
    sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
    a.out.mkdir(parents=True,exist_ok=True);rows=load(a.out/'manifest.json')
    if a.import_existing: import_existing(a.out,rows,a.world)
    if a.capture: capture(a.out,rows,a.world,a.family)
    prior=None
    if a.labels:
        data=json.loads(a.labels.read_text(encoding='utf-8'))
        if data.get('schema')!='rescue_human_review_v1': raise ValueError('LABEL_SCHEMA')
        prior=data['labels']
    review(a.out,rows,prior)
    print('DATASET_READY_NO_MOTION',len(rows))

if __name__=='__main__':main()
