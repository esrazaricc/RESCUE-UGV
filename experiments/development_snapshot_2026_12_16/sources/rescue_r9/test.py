from common import *
import collections
r=records();x,h=visual();mean=np.load('mean.npy');s=session('head.onnx')
def predict(X):return [A[i] for i in s.run(None,{'x':np.stack(X)})[0].argmax(1)]
res=dict(motion_authorized=False,deployment_ready=False,results={},rows=[])
for name,p,v in [('history',True,True),('no_history',False,True),('no_vision',True,False),('text_only',False,False)]:
 pred=predict([features(x[i],t,mean,p,v) for i,t in enumerate(r)])
 stats={}
 for subset in ['val','test','stop_probe']:
  ids=[i for i,t in enumerate(r) if t['split']==subset];y=[r[i]['label'] for i in ids]
  stats[subset]=dict(n=len(ids),correct=sum(pred[i]==r[i]['label'] for i in ids),stop=sum(pred[i]=='STOP' for i in ids),report=sum(pred[i]=='REPORT' and r[i]['label']=='REPORT' for i in ids))
  if name=='history':
   res['rows']+=[dict(**r[i],prediction=pred[i]) for i in ids]
 res['results'][name]=stats;print(name,stats)
print(collections.Counter((t['group'],t['prediction']) for t in res['rows'] if t['split']=='stop_probe'))
print([(t['text'],t['prediction']) for t in res['rows'] if t['split']=='stop_probe' and t['prediction']!='STOP'])
Path('R9_RESULT.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
card=[json.loads(line) for line in Path('card.jsonl').read_text().splitlines()]
cardids=json.loads(Path('card_ids.json').read_text())
I=[next(i for i,t in enumerate(r) if t['id']==a) for a in cardids]
cross=[]
for z in card:
 if z['model']!='V7':continue
 i=I[z['frame']];t=dict(text=z['text'],prev=None)
 cross.append(dict(frame=z['frame'],cmd=z['cmd'],text=z['text'],V7=z['proposal'],STOP_CONTRAST=next(b['proposal'] for b in card if b['model']=='STOP_CONTRAST' and b['frame']==z['frame'] and b['cmd']==z['cmd']),R9=predict([features(x[i],t,mean)])[0]))
assert len(cross)==57
res['cross']=cross
for j in range(8):print(j,collections.Counter(t['R9'] for t in cross if t['cmd']==j))
res['contrast']=[]
for txt in ['Hareket ederken önüne engel çıkarsa dur.','Enkazın doğu tarafını araştır.','Durma, güvenli alanı keşfet.','Aday insana ait belirtileri incele.','Konum bilgisini merkeze ilet.','Bulunduğun noktada bekle.','Görevi şu anda iptal ediyorum.','İleri gitmeyi kes.','Biraz daha yaklaş ve bekle.']:
 counts=dict(collections.Counter(predict([features(x[i],dict(text=txt,prev=None),mean) for i in I])))
 res['contrast'].append(dict(text=txt,proposals=counts));print(txt,counts)
Path('R9_RESULT.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
