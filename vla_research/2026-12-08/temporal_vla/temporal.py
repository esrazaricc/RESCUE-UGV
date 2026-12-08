"""Offline temporal policy. No ROS control, no teacher state at inference."""
import torch
from torch import nn
from torch.nn import functional as F
ACTIONS=('EXPLORE_REGION','TURN_LEFT','TURN_RIGHT','VERIFY_VICTIM','APPROACH_VICTIM','REPORT_VICTIM','STOP','CHANGE_VIEWPOINT')
INSTRUCTION='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
DIM=720*2+24+8*3+6+8+4+5 # RGB, aerial, depth, scan, odom, detection, thermal, availability
START=len(ACTIONS)

def text_tokens(s):
    b=list(s.encode('utf-8')[:256]);return torch.tensor([x+1 for x in b]+[0]*(256-len(b)),dtype=torch.long)

class TemporalVLA(nn.Module):
    def __init__(self):
        super().__init__()
        self.ground=nn.Sequential(nn.Linear(720,96),nn.LayerNorm(96),nn.SiLU())
        self.aerial=nn.Sequential(nn.Linear(720,48),nn.LayerNorm(48),nn.SiLU())
        self.sensors=nn.Sequential(nn.Linear(DIM-1440,64),nn.LayerNorm(64),nn.SiLU())
        self.text=nn.Embedding(257,24,padding_idx=0);self.text_conv=nn.Conv1d(24,32,5,padding=2)
        self.previous=nn.Embedding(len(ACTIONS)+1,16)
        self.fusion=nn.Sequential(nn.Linear(96+48+64+32+16,128),nn.LayerNorm(128),nn.SiLU())
        self.memory=nn.GRU(128,96,batch_first=True)
        self.head=nn.Linear(96,len(ACTIONS))
    def forward(self,obs,text,previous,hidden=None,mode='full'):
        # obs [B,T,DIM], text [B,256], previous [B,T] actual preceding action only.
        if mode=='no_vision':
            obs=obs.clone();obs[...,:1440]=0;obs[...,1494:1502]=0;obs[...,1506]=0 # YOLO and aerial availability
        t=self.text_conv(self.text(text).transpose(1,2)).relu();mask=text.ne(0).unsqueeze(1)
        t=(t*mask).sum(-1)/mask.sum(-1).clamp_min(1)
        p=self.previous(previous)
        if mode=='no_history':p=self.previous(torch.full_like(previous,START))
        x=self.fusion(torch.cat([self.ground(obs[...,:720]),self.aerial(obs[...,720:1440]),self.sensors(obs[...,1440:]),t[:,None,:].expand(-1,obs.shape[1],-1),p],-1))
        if mode=='no_history':
            b,n,d=x.shape;y,_=self.memory(x.reshape(b*n,1,d));return self.head(y.reshape(b,n,-1)),None
        y,h=self.memory(x,hidden);return self.head(y),h
