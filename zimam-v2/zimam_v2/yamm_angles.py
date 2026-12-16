"""Rotation-tolerant, causal motion and appearance scores for a short person track."""
from pathlib import Path
import hashlib
import numpy as np

HASH='a35b5431247144ac9d429ed9e7d31ecb45f0340dbe032688a9b810c2053436ea'
XY=np.linspace(-.9,.9,10,dtype=np.float32)
R=np.hypot(XY[None,:],XY[:,None])
RINGS=np.stack([(R<.27),((R>=.27)&(R<.55)),((R>=.55)&(R<.78)),(R>=.78)]).reshape(4,100).astype(np.float32)
RINGS/=RINGS.sum(axis=1,keepdims=True)

def describe_window(seq):
    if len(seq)<11:return None
    a=list(seq)[-11:]
    ts=np.array([s[0] for s in a])
    dt=np.diff(ts)
    if ts[-1]-ts[0]<1.18 or ts[-1]-ts[0]>2.27 or dt.min()<=0 or dt.max()>.39:return None
    # Axes of the silhouette are relative to the torso, not the camera.
    shape=np.stack([s[1][0] for s in a])
    masks=np.stack([s[1][1] for s in a]).reshape(len(a),-1)
    qual=np.array([s[1][2] for s in a])
    emb=np.stack([s[4] for s in a])
    pooled=emb.mean(0)
    pooled/=max(1e-7,np.linalg.norm(pooled))
    angle=shape[:,11:13]
    turns=np.linalg.norm(np.diff(angle,axis=0),axis=1)
    scaled=shape[:,[0,1,2,3,4,5,10]]
    rings=masks@RINGS.T
    motion=np.abs(np.diff(masks,axis=0))@RINGS.T
    form=np.column_stack((scaled,rings))
    delta=np.diff(form,axis=0)
    reversals=np.sqrt(np.maximum(0,-delta[1:]*delta[:-1]).mean(0))
    norm=np.linalg.norm(np.diff(emb,axis=0),axis=1)
    # Compare activity inside the person with the moving water at the rim.
    dynamics=np.r_[form.mean(0),form.std(0),np.ptp(form,axis=0),
        np.abs(delta).mean(0),reversals,motion.mean(0),motion.std(0),
        turns.mean(),turns.std(),qual.mean(),qual.std(),norm.mean(),norm.std(),
        np.linalg.norm(emb.std(0)),np.linalg.norm(angle.mean(0)),
        np.mean(motion[:,1]-motion[:,3])]
    return dynamics,pooled

class Angles:
    def __init__(self,path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH:raise ValueError("Unexpected Y08 weights")
            f.seek(0)
            with np.load(f,allow_pickle=False) as z:
                for name,shape in [('mu',(72,)),('std',(72,)),('motion',(72,)),('context',(768,)),('bias',(2,))]:
                    v=z[name]
                    if v.shape!=shape or not np.isfinite(v).all():raise ValueError("Invalid Y08 weights")
                    setattr(self,name,v)
                if np.min(self.std)<=0:raise ValueError("Invalid Y08 scale")
    def scores(self,values):
        x,v=values
        a=np.clip((x-self.mu)/self.std,-3,3)@self.motion
        b=v@self.context
        return 1/(1+np.exp(-np.clip(np.array([a,b])+self.bias,-24,24)))
