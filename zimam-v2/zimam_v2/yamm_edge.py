"""Measure truncated people on four reflected strips. Only retain real pixels."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .core import Detection,iou
from .yamm_temporal import WATER
from .yamm_verify import encode,patch

def strips(frame):
    h,w=frame.shape[:2]
    H=min(768,round(960*h/w))
    im=cv2.resize(frame,(960,H),interpolation=cv2.INTER_AREA)
    # Standardize each image boundary as the top boundary.
    regions=(im,im[::-1],im.transpose(1,0,2),im[:,::-1].transpose(1,0,2))
    out=np.zeros((4,96,960,3),np.uint8)
    for k,r in enumerate(regions):
        s=r[:64,:960];n=s.shape[1]
        out[k,:,:n]=cv2.copyMakeBorder(s,32,0,0,0,cv2.BORDER_REFLECT_101)
        if n<960:out[k,:,n:]=out[k,:,n-1:n]
    return out,H

def clip_box(k,box,H):
    a,b,c,d=box
    u=960 if k<2 else H
    v=H if k<2 else 960
    if c<=0 or a>=u or d<5 or b>6 or b+d<1:return None
    x1,y1,x2,y2=max(a,0)/u,max(b,0)/v,min(c,u)/u,min(d,v)/v
    if min((x2-x1)*u,(y2-y1)*v)<4:return None
    return ((x1,y1,x2,y2),(x1,1-y2,x2,1-y1),(y1,x1,y2,x2),(1-y2,x1,1-y1,x2))[k]

@torch.inference_mode()
def predict_edges(locator,frames):
    if not frames:return []
    if frames[0].shape[1]<1400 or frames[0].shape[0]<700:return [[] for f in frames]
    parts,H=zip(*(strips(im) for im in frames))
    inp=torch.from_numpy(np.concatenate(parts)).to(locator.device).permute(0,3,1,2).float()/255
    z=locator.net(inp)
    m=z[:,0:1].sigmoid()
    m=m*(F.max_pool2d(m,5,1,2)==m)
    vals,idx=m[:,:,8:13].flatten(1).topk(4,dim=1)
    width=z.size(3)
    idx=idx+width*8
    offsets=z[:,1:].flatten(2).gather(2,idx[:,None].expand(-1,4,-1)).transpose(1,2)
    xy=torch.stack((idx%width,idx//width-8),2)*4+offsets[:,:,:2].clamp(-1,1)*4
    wh=offsets[:,:,2:].clamp(-1.4,1.0).exp()*16
    pred=torch.cat((vals[:,:,None],xy-wh/2,xy+wh/2),-1).cpu().numpy().reshape(len(frames),4,4,5)
    out=[]
    for height,batch in zip(H,pred):
        det=[]
        for k,row in enumerate(batch):
            for score,*coords in row:
                if score<.33:break
                b=clip_box(k,list(map(float,coords)),height)
                if b is not None:det.append(Detection(WATER,float(score),b))
        keep=[]
        for d in sorted(det,key=lambda d:-d.score):
            if not any(iou(d.box,a.box)>.28 for a in keep):keep.append(d)
        out.append(keep[:4])
    return out

def edges(locator,verifier,frame):
    ds=predict_edges(locator,[frame])[0]
    if not ds:return []
    return list(zip(ds,encode(verifier.net,[patch(frame,d.box) for d in ds]),strict=True))
