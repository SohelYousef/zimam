"""Short causal windows and a second check of glare-obscured proposals."""
from pathlib import Path
import hashlib
import numpy as np
from .yamm_reach import features
HASH="1721126b14c1b7a471f18656b1ec319bdd5e6fe997228fe1d06071c955ea5c72"
def signature(seq,old,ctx):
    """Eight observed views. Interpolation only for the shape descriptor."""
    if len(seq)<8:return None
    chunk=list(seq)[-8:]
    t=np.array([v[0] for v in chunk])
    if not .88<=t[-1]-t[0]<=1.65 or np.max(np.diff(t))>.39:return None
    # Match the Y06 descriptor length on a normalised phase axis.
    indices=np.round(np.linspace(0,7,9)).astype(int)
    x=features([(idx*.21,chunk[k][1]) for idx,k in enumerate(indices)])
    vec=np.stack([q[4] for q in chunk])
    mu=vec.mean(0);mu/=max(1e-8,np.linalg.norm(mu))
    refs=old.reference@mu
    support=ctx.proto@mu
    delta=np.linalg.norm(np.diff(vec,axis=0),axis=1)
    return np.r_[x,delta.mean(),delta.std(),np.linalg.norm(vec.std(0)),refs,support,mu]

def prob(logit):return float(1/(1+np.exp(-np.clip(logit,-30,30))))

class Short:
    def __init__(self,path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH:raise ValueError("Unexpected Y07 weights")
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                for k,shape in (('mu',(860,)),('scale',(860,)),('W',(860,)),('b',(1,)),('V',(768,)),('c',(1,))):
                    z=data[k]
                    if z.shape!=shape or not np.isfinite(z).all():raise ValueError("Invalid Y07 arrays")
                    setattr(self,k,z)
                if (self.scale<=0).any():raise ValueError("Invalid Y07 scale")
    def recover(self,vec):
        return prob(vec@self.V+self.c[0])
    def reach(self,x):
        return prob(np.clip((x-self.mu)/self.scale,-3,3)@self.W+self.b[0])
