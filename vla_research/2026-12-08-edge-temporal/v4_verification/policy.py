"""Small learned, language-conditioned skill baseline. No ROS or simulator state."""
import hashlib, re, unicodedata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
PROMPT='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
INTENTS=('FIND_APPROACH_REPORT','FIND_REPORT','STOP','UNSUPPORTED')
ACTIONS=('EXPLORE','VERIFY','APPROACH','REPORT','STOP')
D=1024

def normal(s):
    return ' '.join(unicodedata.normalize('NFC',s.casefold().replace('i\u0307','i')).split())

def text_features(s):
    s=' '+normal(s)+' '; x=np.zeros(D,np.float32)
    for n in (2,3,4,5):
        for i in range(len(s)-n+1):
            k=int.from_bytes(hashlib.blake2b(s[i:i+n].encode(),digest_size=4).digest(),'little')%D;x[k]+=1
    return x/max(np.linalg.norm(x),1e-6)

def softmax(x):
    z=x-np.max(x,axis=-1,keepdims=True);e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)

def state(conf=0,track=0,distance=None,bearing=0,fail=0,step=0,reported=False):
    return np.array([np.clip(conf,0,1),min(track,3)/3,0 if distance is None else np.clip(distance/10,0,1),float(distance is not None),min(abs(bearing)/1.4,1),min(fail,3)/3,min(step,36)/36,float(reported)],np.float32)

class Policy:
    def __init__(self,path=ROOT/'policy.npz'):
        with np.load(path,allow_pickle=False) as z:self.w={k:z[k] for k in z.files}
    def language(self,s):
        p=softmax(text_features(s)@self.w['lang_w']+self.w['lang_b']);return p
    def intent(self,s):
        p=self.language(s);i=int(p.argmax());t=normal(s)
        # Safety interlock, not task planning: unsupported/negated motion never enabled.
        if re.search(r'\b(dur|durun|bekle|bekleyin|durdur\w*|iptal|hareket etme|ilerleme|yaklaşma|yapma|gitme|bulma|bildirme|raporlama|dönme|arama yapma)\b',t) and not re.search(r'\byaklaşma (?:görevi|işlemi)',t):
            return ('STOP' if i==2 else 'UNSUPPORTED'),p
        if len(t)>400 or p[i]<.72 or i==3:return 'UNSUPPORTED',p
        return INTENTS[i],p
    def scores(self,lang,obs):
        x=np.concatenate([lang,obs]);return softmax(np.maximum(0,x@self.w['a1']+self.w['b1'])@self.w['a2']+self.w['b2'])
    def decide(self,lang,obs):return ACTIONS[int(self.scores(lang,obs).argmax())]
    def rank(self,features):return np.asarray(features)@self.w['rank_w']+self.w['rank_b']
