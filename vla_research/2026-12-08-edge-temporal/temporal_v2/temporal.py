"""Learned multimodal fusion with a recurrent state. No motion or world state."""
import torch
from torch import nn
from spatial import block
ACTIONS=('EXPLORE_REGION','TURN_LEFT','TURN_RIGHT','VERIFY_VICTIM','APPROACH_VICTIM','REPORT_VICTIM','STOP','CHANGE_VIEWPOINT')
INSTRUCTION='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
START=len(ACTIONS)
# two 480-dimensional learned RGBD/RGB embeddings, 2x60x80 thermal,
# 3x360 angular LiDAR, 6 odometry, 2 modality availability flags
DIM=960+9600+1080+6+2

def text_tokens(s):
    b=list(s.encode('utf8')[:256]);return torch.tensor([v+1 for v in b]+[0]*(256-len(b)),dtype=torch.long)
class TemporalVLA(nn.Module):
    def __init__(self):
        super().__init__();self.ground=nn.Sequential(nn.Linear(480,96),nn.LayerNorm(96),nn.SiLU());self.aerial=nn.Sequential(nn.Linear(480,32),nn.LayerNorm(32),nn.SiLU());self.thermal=nn.Sequential(block(2,8,2),block(8,16,2),nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(240,32),nn.SiLU());self.lidar=nn.Sequential(nn.Conv1d(3,16,5,2,2,padding_mode='circular'),nn.SiLU(),nn.Conv1d(16,16,5,2,2,padding_mode='circular'),nn.SiLU(),nn.Flatten(),nn.Linear(16*90,32),nn.SiLU());self.text=nn.Embedding(257,24,padding_idx=0);self.text_conv=nn.Conv1d(24,32,5,padding=2);self.prev=nn.Embedding(9,16);self.fuse=nn.Sequential(nn.Linear(96+32+32+32+6+2+32+16,128),nn.LayerNorm(128),nn.SiLU());self.gru=nn.GRU(128,96,batch_first=True);self.head=nn.Linear(96,8)
    def forward(self,obs,text,previous,hidden=None,mode='full'):
        b,t,_=obs.shape
        g,a=obs[...,:480],obs[...,480:960];th=obs[...,960:10560];li=obs[...,10560:11640];od=obs[...,11640:11646];av=obs[...,11646:]
        if mode=='no_vision':g=torch.zeros_like(g);a=torch.zeros_like(a);av=torch.cat((torch.zeros_like(av[...,:1]),av[...,1:]),-1)
        if mode=='no_thermal':th=torch.zeros_like(th);av=torch.cat((av[...,:1],torch.zeros_like(av[...,1:])),-1)
        if mode=='no_history':previous=torch.full_like(previous,START)
        if mode=='no_language':text=torch.zeros_like(text)
        if mode=='no_lidar':li=torch.zeros_like(li)
        g=self.ground(g);a=self.aerial(a)*av[...,:1];th=self.thermal(th.reshape(b*t,2,60,80)).reshape(b,t,32)*av[...,1:];li=self.lidar(li.reshape(b*t,3,360)).reshape(b,t,32)
        tx=self.text_conv(self.text(text).transpose(1,2)).relu();m=text.ne(0).unsqueeze(1);tx=(tx*m).sum(-1)/m.sum(-1).clamp_min(1)
        x=self.fuse(torch.cat((g,a,th,li,od,av,tx[:,None,:].expand(-1,t,-1),self.prev(previous)),-1))
        if mode=='no_history':y,_=self.gru(x.reshape(b*t,1,128));return self.head(y.reshape(b,t,96)),None
        y,h=self.gru(x,hidden);return self.head(y),h
