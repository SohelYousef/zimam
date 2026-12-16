"""Glint compression and a short, rotation-invariant motion window."""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from .yamm_reach import describe
from .yamm_angles import RINGS

HASH='4a03b0efa952efd075a3636a43739c7a193d1c62a0b64b3b8e9bd865091e9b47'
K=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def deglint(tile):
    # Estimate the specular component above a local opening. Continuous
    # bright surfaces, such as a white suit, are largely preserved.
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    baseline=cv2.morphologyEx(gray,cv2.MORPH_OPEN,K)
    peak=cv2.subtract(gray,baseline)
    mask=(gray>=146)&(peak>=23)
    strength=float(mask.mean())
    if strength<.006:return tile,strength
    attenuation=np.clip((gray.astype(np.float32)-110)/50,0,1)*.86
    correction=np.uint8(attenuation*np.maximum(peak.astype(np.float32)-10,0))
    return cv2.subtract(tile,cv2.cvtColor(correction,cv2.COLOR_GRAY2BGR)),strength

def prepare(frame,b):
    h,w=frame.shape[:2];x,y,r,d=b
    cx,cy=(x+r)*w*.5,(y+d)*h*.5
    s=max(18,max((r-x)*w,(d-y)*h))
    radius=round(min(156,max(49,1.65*s)))
    a=max(0,round(cx)-radius);c=min(w,round(cx)+radius)
    top=max(0,round(cy)-radius);bottom=min(h,round(cy)+radius)
    tile=frame[top:bottom,a:c]
    if not tile.size:return frame,0.
    cleaned,fraction=deglint(tile)
    if cleaned is tile:return frame,fraction
    # Never overwrite a shared source frame or modify the next person's input.
    result=frame.copy()
    result[top:bottom,a:c]=cleaned
    return result,fraction

def motion(seq):
    if len(seq)<7:return None
    z=list(seq)[-7:]
    t=np.array([q[0] for q in z]);dt=np.diff(t)
    if np.any(dt<=0) or dt.max()>.40 or not .72<=t[-1]-t[0]<=1.62:return None
    shape=np.stack([q[1][0] for q in z])
    masks=np.stack([q[1][1] for q in z]).reshape(len(z),100)
    a=shape[:,[0,1,2,3,4,5,10]]
    rings=masks@RINGS.T
    m=np.abs(np.diff(masks,axis=0))@RINGS.T
    ang=shape[:,11:13]
    form=np.column_stack((a,rings))
    d=np.diff(form,axis=0)
    vec=np.stack([q[4] for q in z])
    delta=np.linalg.norm(np.diff(vec,axis=0),axis=1)
    mean=vec.mean(0);mean/=max(1e-6,np.linalg.norm(mean))
    x=np.r_[form.mean(0),form.std(0),np.ptp(form,axis=0),np.abs(d).mean(0),
            np.sqrt(np.maximum(0,-d[1:]*d[:-1]).mean(0)),m.mean(0),m.std(0),
            np.linalg.norm(ang.mean(0)),np.linalg.norm(np.diff(ang,axis=0),axis=1).mean(),
            delta.mean(),delta.std(),np.linalg.norm(vec.std(0)),
            np.mean(m[:,1]-.5*m[:,2]),np.ptp(a[:,0])*np.ptp(a[:,2])]
    return x,mean

class Burst:
    def __init__(self,path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=HASH:raise ValueError('Unexpected Y09 weights')
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                for k,shape in [('mu',(70,)),('std',(70,)),('w',(70,)),('v',(768,)),('b',(2,))]:
                    a=data[k]
                    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid Y09 weights')
                    setattr(self,k,a)
                if self.std.min()<=0:raise ValueError('Invalid Y09 scale')
    def scores(self,descriptor):
        x,mean=descriptor
        z=np.array([np.clip((x-self.mu)/self.std,-3,3)@self.w,mean@self.v])+self.b
        return 1/(1+np.exp(-np.clip(z,-25,25)))
