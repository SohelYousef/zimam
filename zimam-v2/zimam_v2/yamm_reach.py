"""Short causal arm-motion windows in coordinates relative to a swimmer."""
import cv2
import numpy as np
from collections import deque
from pathlib import Path
import hashlib

HASH='fdf6190a22e9182e0189c758174a6c4d76b7f6063a7da76a41716148e57432d2'
x,y=np.meshgrid(np.linspace(-1,1,40,dtype=np.float32),np.linspace(-1,1,40,dtype=np.float32))
radius=np.hypot(x,y)
rim=radius>.88
inside=radius<.37
edge=np.clip((.87-radius)*5,0,1)

def cut(frame,box):
    h,w=frame.shape[:2]
    a,b,c,d=box
    side=max((c-a)*w,(d-b)*h)*1.62
    u,v=(a+c)*w/2,(b+d)*h/2
    scale=side/40
    transform=np.float32([[scale,0,u-scale*19.5],[0,scale,v-scale*19.5]])
    return cv2.warpAffine(frame,transform,(40,40),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE)

def describe(im):
    # A bright reflection is weak evidence of a limb against a dark torso.
    a=cv2.GaussianBlur(im,(3,3),.65).astype(np.float32)
    diff=a-np.median(a[rim],axis=0)
    gray=diff.mean(axis=2)
    noise=max(4.,float(np.median(np.abs(gray[rim]))))
    center=gray[inside]
    dark=-np.percentile(center,12)
    light=np.percentile(center,88)
    signed=-gray if dark>.65*light else gray
    contrast=max(11.,float(np.percentile(signed[inside],90)))
    raw=np.clip((signed-max(noise*1.35,contrast*.18))/(contrast*.62),0,1)
    mask=raw*edge
    m=mask.sum()+1e-5
    cx=np.clip((mask*x).sum()/m,-.22,.22)
    cy=np.clip((mask*y).sum()/m,-.22,.22)
    dx,dy=x-cx,y-cy
    xx=(mask*dx**2).sum()/m
    yy=(mask*dy**2).sum()/m
    xy=(mask*dx*dy).sum()/m
    angle=.5*np.arctan2(2*xy,xx-yy)
    u=dx*np.cos(angle)+dy*np.sin(angle)
    v=dy*np.cos(angle)-dx*np.sin(angle)
    axis=np.hypot(xx-yy,2*xy)/(xx+yy+.001)
    def extent(q):
        return float((mask*np.clip((q-.29)*5,0,1)).sum()/m)
    l,r=extent(u),extent(-u)
    shape=np.array([axis,np.sqrt(xx+yy),l+r,min(l,r),abs(l-r),extent(np.abs(v)),
        extent(np.abs(dx)),extent(np.abs(dy)),xx-yy,xy*2,m/400,np.cos(angle*2)*axis,np.sin(angle*2)*axis],np.float32)
    return shape,cv2.resize(mask,(10,10),interpolation=cv2.INTER_AREA),float(np.clip(contrast/(noise+5),0,8))

def features(seq):
    times=np.array([q[0] for q in seq])
    if len(times)<9 or times[-1]-times[0]<1.55:return None
    samples=[q[1] for q in seq]
    a=np.stack([q[0] for q in samples])
    masks=np.stack([q[1] for q in samples])
    qual=np.array([q[2] for q in samples])
    dif=np.diff(a,axis=0)
    turns=np.sqrt(np.maximum(0,-dif[1:]*dif[:-1]).mean(0))
    dist=np.abs(masks[1:]-masks[:-1])
    radial=np.sqrt(np.add.outer(np.linspace(-1,1,10)**2,np.linspace(-1,1,10)**2))
    changes=np.stack([dist[:,radial<=.35].mean(1),dist[:,(radial>.35)&(radial<.73)].mean(1),
                      dist[:,radial>=.73].mean(1)],axis=1)
    return np.concatenate([a.mean(0),a.std(0),np.abs(dif).mean(0),turns,
        np.ptp(a,axis=0),changes.mean(0),changes.std(0),[qual.mean(),qual.std()]])

class Motion:
    def __init__(self,path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH:raise ValueError("Unexpected Y06 motion model")
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                for k,shape in (('mu',(73,)),('scale',(73,)),('weight',(73,)),('bias',(1,)),('reference',(4,768))):
                    z=data[k]
                    if z.shape!=shape or not np.isfinite(z).all():raise ValueError("Invalid Y06 motion arrays")
                    setattr(self,k,z)
                if (self.scale<=0).any():raise ValueError("Invalid Y06 scales")
    def score(self,a):
        logit=np.clip((a-self.mu)/self.scale,-3,3)@self.weight+self.bias[0]
        return float(1/(1+np.exp(-np.clip(logit,-30,30))))
