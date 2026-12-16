"""Small-object heatmap head for distant, partially visible swimmers."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .core import Detection
from .yamm_temporal import WATER

DIGEST="27795f62c93e069ed9c77de51b2cf849d1ac2a561f406438914909cd34ecd278"
def layer(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class Heat(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(layer(6,16),layer(16,24,2),layer(24,24),
                                layer(24,40,2),layer(40,40),layer(40,48),layer(48,48))
        self.head=nn.Conv2d(48,5,1)
    def forward(self,x):
        avg=F.avg_pool2d(x,11,1,5,count_include_pad=False)
        z=torch.cat(((x-.45)*3,((x-avg)*9).clamp(-3,3)),1)
        return self.head(self.stem(z))

class Locator:
    def __init__(self,path,device):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=DIGEST:
                raise ValueError("Unexpected Y06 heatmap weights")
            f.seek(0)
            self.net=Heat()
            with np.load(f,allow_pickle=False) as data:
                state={k:torch.from_numpy(data[k]) for k in self.net.state_dict()}
            if any(not torch.isfinite(x).all() for x in state.values()):
                raise ValueError("Invalid Y06 heatmap")
        self.device=device
        self.net.load_state_dict(state,strict=True)
        self.net.to(device,memory_format=torch.channels_last).eval()
    @torch.inference_mode()
    def batch(self,frames):
        h,w=frames[0].shape[:2]
        if w<1400 or h<700:return [[] for f in frames]
        scale=960/w
        H=min(768,round(h*scale))
        raw=np.stack([cv2.resize(f,(960,H),interpolation=cv2.INTER_AREA) for f in frames])
        x=torch.from_numpy(raw).to(self.device).permute(0,3,1,2).float()/255
        out=self.net(x)
        heat=out[:,0:1].sigmoid()
        maxima=F.max_pool2d(heat,5,1,2)
        scores,idx=(heat*(heat==maxima)).flatten(1).topk(12,dim=1)
        vec=out[:,1:].flatten(2).gather(2,idx[:,None].expand(-1,4,-1)).transpose(1,2)
        xy=torch.stack((idx%out.size(3),idx//out.size(3)),2)*4+vec[:,:,:2].clamp(-1,1)*4
        wh=vec[:,:,2:4].clamp(-1.4,1.0).exp()*16
        pred=torch.cat((scores[:,:,None],xy-wh/2,xy+wh/2),-1).cpu().numpy()
        results=[]
        for row in pred:
            ds=[]
            for score,a,b,c,d in row:
                if score<.16:break
                if a<0 or b<0 or c>960 or d>H:continue
                box=tuple(float(q) for q in (a/960,b/H,c/960,d/H))
                ds.append(Detection(WATER,float(score),box))
            results.append(ds)
        return results
