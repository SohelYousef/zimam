"""Short causal swim-vs-reach check. No second detector or extra network inference."""
from pathlib import Path
import hashlib
import numpy as np

HASH='2c99dd60b2b0ecb1c326d87a68a38164c1773db3cf23ed848f9add38318cbd9c'

def describe_stroke(seq):
    # A stable body axis with rhythmic extensions is common in swimming.
    if len(seq)<7:return None
    seg=list(seq)[-12:]
    t=np.array([p[0] for p in seg])
    if t[-1]-t[0]<.7 or np.any(np.diff(t)<=0) or np.diff(t).max()>.42:return None
    a=np.stack([p[1][0] for p in seg])
    vec=np.stack([p[4] for p in seg])
    form=a[:,[0,1,2,3,4,5,10]]
    axis=a[:,11:13]
    mask=np.stack([p[1][1] for p in seg]).reshape(len(seg),100)
    shift=np.linalg.norm(np.diff(vec,axis=0),axis=1)
    movement=np.diff(form,axis=0)
    turns=np.linalg.norm(np.diff(axis,axis=0),axis=1)
    sig=np.linalg.norm(axis.mean(0))/(.02+a[:,0].mean())
    # Compare pose recurrence with frame-to-frame movement, across short lags.
    dm=np.abs(np.diff(mask,axis=0)).mean(axis=1)
    repeat=[np.abs(mask[i:]-mask[:-i]).mean()/(.015+dm.mean()) for i in (2,3,4,5,6)]
    span=np.linalg.norm(axis-axis.mean(0),axis=1)
    x=np.r_[form.mean(0),form.std(0),np.ptp(form,axis=0),np.abs(movement).mean(0),
            np.sqrt(np.maximum(0,-movement[1:]*movement[:-1]).mean(0)),
            sig,np.linalg.norm(axis.mean(0)),turns.mean(),turns.std(),span.mean(),
            dm.mean(),dm.std(),shift.mean(),shift.std(),np.linalg.norm(vec.std(0)),repeat]
    mean=vec.mean(0);mean/=max(1e-8,np.linalg.norm(mean))
    return x,mean

class Stroke:
    def __init__(self,path):
        with Path(path).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=HASH:raise ValueError('Unexpected Y10 weights')
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                for k,shape in [('mu',(50,)),('std',(50,)),('w',(50,)),('v',(768,)),('b',(2,))]:
                    a=data[k]
                    if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid Y10 weights')
                    setattr(self,k,a)
                if self.std.min()<=0:raise ValueError('Invalid Y10 scale')
    def score(self,descriptor):
        x,v=descriptor
        logits=np.array([np.clip((x-self.mu)/self.std,-3,3)@self.w,v@self.v])+self.b
        return 1/(1+np.exp(-np.clip(logits,-28,28)))
