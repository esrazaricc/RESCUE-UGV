from common import *
from sklearn.linear_model import LogisticRegression
from onnx import helper as H,TensorProto as T,numpy_helper as NH,checker,save
# Additional text is authored, not a new robot trajectory.
texts={
 'STOP':['Şu an dur ve konumunu koru','Bekle, robotu durdur','İlerlemeyi şimdi kes','Rotayı iptal et','Hareketi derhal sonlandır','Bulunduğun yerde kal','Hareket etme ve bekle','Bütün komutları geri çek','Sürüşe devam etme','Navigasyonu durdur ve bekle','Hedefe gitmeyi iptal et','Şimdi ilerlemeyi bırak','İlerleme, orada bekle','Tekerlekleri durdur','Görevi iptal ediyorum','Hareketi bırak ve sabit kal','Yol almayı kes','Mevcut konumu koru','Emri geri alıyorum','Dönüşü kes ve bekle','Emniyet için dur','Tüm sürüşü durdur','Hemen bekle','Derhal hareketsiz kal'],
 'EXPLORE':['Alanı tara','Çevreyi güvenle keşfet','Enkazda arama yap'],
 'VERIFY':['Görünen kişiyi doğrula','Kazazede adayını kontrol et','İnsanı sensörlerle teyit et'],
 'APPROACH':['Doğrulanan kişiye yaklaş','Hedefe güvenli mesafeye kadar git ve dur','Kazazedeye yaklaş ve bekle'],
 'REPORT':['Kazazedenin konumunu bildir','Hedef bilgisini raporla','Bulduğun kişiyi bildir']}
r=records();x,h=visual();tr=[i for i,t in enumerate(r) if t['split']=='train']
assert not ({h[i] for i in tr}&{h[i] for i,t in enumerate(r) if t['split']!='train'})
mean=x[tr].mean(0);X=[];Y=[];rng=np.random.default_rng(9)
for i in tr:
 X.append(features(x[i],r[i],mean));Y.append(A.index(r[i]['label']))
for a,cmds in texts.items():
 for txt in cmds:
  for i in rng.choice([i for i in tr if r[i]['label']==a or a=='STOP'],size=3,replace=False):
   X.append(features(x[i],dict(text=txt,prev=r[i]['prev']),mean));Y.append(A.index(a))
m=LogisticRegression(class_weight='balanced',C=4,max_iter=1000,random_state=9).fit(np.stack(X),Y)
W=m.coef_.T.astype('float32');b=m.intercept_.astype('float32')
g=H.make_graph([H.make_node('Gemm',['x','W','b'],['scores'])],'r9',[H.make_tensor_value_info('x',T.FLOAT,[None,len(W)])],[H.make_tensor_value_info('scores',T.FLOAT,[None,5])],[NH.from_array(W,'W'),NH.from_array(b,'b')])
model=H.make_model(g,opset_imports=[H.make_opsetid('',17)]);model.ir_version=9;checker.check_model(model);save(model,'head.onnx')
np.save('mean.npy',mean);Path('augmentation.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2))
assert np.allclose(m.decision_function(np.stack(X)),session('head.onnx').run(None,{'x':np.stack(X)})[0],atol=1e-4)
print(len(tr),len(X),len(set(t['text'] for t in r if t['split']=='stop_probe') & set(texts['STOP'])))
