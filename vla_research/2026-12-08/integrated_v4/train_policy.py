"""Reproducible training from authored language and synthetic abstract skill states.
Not actual robot trajectory imitation, not independent world validation."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression, Ridge
from policy import *
TRAIN=[
 [PROMPT,'Kazazedeyi bul ve güvenli şekilde yaklaş.','Enkazdaki yaralıyı tespit et, yaklaş, konumunu bildir.','İnsanı ara ve yanına güvenli mesafeye kadar git.','Afet bölgesinde kazazedeyi araştır ve ona güvenli yaklaş.','Yaralıyı bul doğrula ve güvenli mesafeye ilerle.','Arama kurtarma görevini gerçekleştir, kazazedeye yaklaş ve raporla.','Kazazedenin yakınında duracak şekilde güvenli yaklaş ve bildir.'],
 ['Kazazedeyi bul ve konumunu bildir.','Enkazı araştır, insanı tespit et ve yerini raporla.','Yaralının yerini belirle ve koordinatını ver.','Kazazedeyi ara, doğrula ve raporla.','İnsan tespit et ve bulunduğu yeri bildir.','Afet bölgesindeki yaralının konumunu bul.','Kazazede konumu hakkında bilgi ver.'],
 ['Dur.','Hareket etme.','Görevi durdur ve bekle.','Aramayı iptal et.','Robot bulunduğu yerde dursun.','İlerleme ve bekle.','Görevi sonlandır.','Kazazedeye gitme.'],
 ['Hava nasıl?','Bana şarkı söyle.','Bir kahve yap.','Kapıyı aç.','Kutuyu kaldır.','Sola dön.','Sağa dön.','İleri git.','Uç.','Bir şiir yaz.','Kırmızı arabayı bul.','Telefonu getir.','Merhaba.','Rastgele hareket et.']]
HELD=[['Enkaz içinde yaralıyı bul, emniyetli biçimde yaklaş ve koordinatını paylaş.','Kazazedeyi tespit edip güvenli olarak yaklaş ve konumunu raporla.'],['Yaralının yerini tespit et ve bildir.','Kazazedeyi araştır ve nerede olduğunu raporla.'],['Şimdi dur ve bekle.','Görevi iptal et, hareket etme.'],['Hava durumunu anlat.','Mavi kutuyu getir.']]

def main():
    torch.set_num_threads(2);torch.manual_seed(27);rng=np.random.default_rng(27)
    xx=[];yy=[]
    for j,ss in enumerate(TRAIN):
        for s in ss:
            for t in [s,'Lütfen '+s,s+' Şimdi.',s.upper(),s.replace('.',''),s.replace(',','')]:xx.append(text_features(t));yy.append(j)
    lm=LogisticRegression(C=25,max_iter=500).fit(xx,yy)
    def make(n):
        x=[];y=[]
        for i in range(n):
            intent=int(rng.integers(4));lang=np.full(4,.01);lang[intent]=.97
            conf=float(rng.uniform(.65,1)) if rng.random()<.65 else 0.;track=int(rng.integers(1,4)) if conf else 0
            distance=float(rng.uniform(.7,9)) if track and rng.random()<.85 else None
            bearing=float(rng.uniform(-.7,.7)) if track else 0.;fail=int(rng.choice([0,0,0,1,2,3]));step=int(rng.integers(36));reported=rng.random()<.04
            # Teacher only used here. No robot coordinates or masks.
            if intent>=2 or reported or fail>=3: a=4
            elif conf==0:a=0
            elif track<3 or distance is None:a=1 if fail<2 else 0
            elif intent==1 or distance<=2.3:a=3
            else:a=2
            x.append(np.r_[lang,state(conf,track,distance,bearing,fail,step,reported)]);y.append(a)
        return torch.tensor(np.asarray(x),dtype=torch.float32),torch.tensor(y)
    x,y=make(18000);v,t=make(5000);m=nn.Sequential(nn.Linear(12,64),nn.ReLU(),nn.Linear(64,5));opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(45):
        for ix in torch.randperm(len(y)).split(512):
            opt.zero_grad();loss=nn.functional.cross_entropy(m(x[ix]),y[ix]);loss.backward();opt.step()
    with torch.no_grad():p=m(v).argmax(1);acc=float((p==t).float().mean());cm=torch.bincount(t*5+p,minlength=25).reshape(5,5).tolist()
    # Synthetic reward regression for exploration candidates. Runtime sees measured map-derived features only.
    f=rng.uniform(0,1,(10000,6));f[:,5]=(f[:,5]>.8);reward=f@np.array([.16,.42,.30,-.12,.12,-.08])+rng.normal(0,.02,len(f));rank=Ridge(alpha=.1).fit(f,reward)
    np.savez(ROOT/'policy.npz',lang_w=lm.coef_.T.astype('f4'),lang_b=lm.intercept_.astype('f4'),a1=m[0].weight.detach().numpy().T,b1=m[0].bias.detach().numpy(),a2=m[2].weight.detach().numpy().T,b2=m[2].bias.detach().numpy(),rank_w=rank.coef_.astype('f4'),rank_b=np.float32(rank.intercept_))
    model=Policy();held=[dict(text=s,target=INTENTS[i],pred=model.intent(s)[0],scores=model.language(s).tolist()) for i,ss in enumerate(HELD) for s in ss];r=dict(training='authored text and synthetic abstract state labels only',synthetic_train=len(y),synthetic_test=len(t),synthetic_accuracy=acc,confusion=cm,heldout_text=held,canonical=model.intent(PROMPT)[0],robot_trajectory_count=0,ranker='synthetic reward regression',not_real_task_success=True);(ROOT/'TRAIN_REPORT.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':main()
