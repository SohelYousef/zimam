"""Y11. Short-lived association after occlusion. No identity outside a video."""
from pathlib import Path
from collections import deque
from math import hypot,log
import hashlib
import numpy as np
from .yamm_temporal import WATER, SIGNAL, STILL
from .yamm import center
from .yamm_y05 import similarity

HASH='46aa41f5836d0d6995a8ba25ef962151a5511b90f7b31a4f257f4d947b8d5019'
MAX_GAP=2.25

def shape(b):
    w,h=(b[2]-b[0])*1920,(b[3]-b[1])*1012
    x,y=center(b)
    return 1920*x,1012*y,max(w,h,12.),max(1.,w*h)

def association(history,now):
    t,box,vec,quality=now
    last,prior,v,oldq=history[-1]
    first,initial,_,_=history[0]
    dt=t-last
    x,y,s,a=shape(prior)
    u,k,r,b=shape(box)
    x0,y0,_,_=shape(initial)
    scale=max(16.,(s+r)*.5)
    elapsed=max(.16,last-first)
    dx,dy=(x-x0)/elapsed,(y-y0)/elapsed
    d=hypot(u-x,k-y)/scale
    pred=hypot(u-x-dx*dt,k-y-dy*dt)/scale
    mid=hypot(u-x-.5*dx*dt,k-y-.5*dy*dt)/scale
    sim=similarity(v,vec)
    mean_sim=sum(similarity(obs[2],vec) for obs in history)/len(history)
    return np.array([sim,mean_sim,abs(log(s/r)),abs(log(a/b)),min(d,pred,mid),
                     d,pred,dt,hypot(dx,dy)/scale,min(oldq,quality)],float)

def activity(state,path):
    # Temporal change of visual features and body shape. Camera motion can
    # translate the entire group, so absolute speed alone is not evidence.
    a=np.asarray([shape(r[1]) for r in path],float)
    v=np.stack([r[2] for r in path])
    side=np.maximum(15.,a[:,2])
    aspect=np.array([log(max(.001,b[2]-b[0])/max(.001,b[3]-b[1])) for t,b,vec,h in path])
    dv=np.linalg.norm(np.diff(v,axis=0),axis=1)
    bend=np.linalg.norm(np.diff(a[:,:2],n=2,axis=0),axis=1)/side[2:]
    return np.r_[state,dv.mean(),dv.std(),dv.max(),np.std(np.log(side)),aspect.std(),
                 np.abs(np.diff(aspect)).mean(),np.std(np.log(a[:,3])),bend.mean()]

class Recovery:
    def __init__(self,path):
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=HASH:
                raise ValueError("Unexpected Y11 weights")
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                for key,length in [('link',10),('swim',20)]:
                    a=data[key]
                    if a.shape!=(3,length+1) or not np.isfinite(a).all() or a[1].min()<=0:
                        raise ValueError("Invalid Y11 coefficients")
                    setattr(self,key,a)
    @staticmethod
    def score(params,x):
        z=np.clip((x-params[0,:-1])/params[1,:-1],-4.,4.)
        logit=z@params[2,:-1]+params[2,-1]
        return float(1/(1+np.exp(-np.clip(logit,-30,30))))

class Continuity:
    """Assign a presentation ID to a new segment only after Y10 has retired the old one.
    Detector tracks, review cases and activity histories stay separate.
    """
    def __init__(self,weights):
        self.weights=weights
        self.reset()
    def reset(self):
        self.paths={}
        self.alias={}
        self.votes={}
        self.until={}
        self.last=-1.
        self.size=None

    def choose(self,t,live,obs):
        options=[]
        for n,(box,vec,human,_) in obs.items():
            if n in self.paths or human<.30 or shape(box)[2]>95:continue
            for old,hist in self.paths.items():
                if old in live or len(hist)<2 or not .75<t-hist[-1][0]<=MAX_GAP:continue
                if hist[-1][0]-hist[0][0]<.13:continue
                x=association(hist,(t,box,vec,human))
                if min(x[0],x[1])<.63 or x[2]>.69 or x[3]>1.24 or x[4]>1.65 or x[5]>6.8:continue
                value=self.weights.score(self.weights.link,x)
                if human<.50 or len(hist)<3:
                    # In a short or degraded segment require exceptionally
                    # consistent context, shape and predicted location.
                    if min(x[0],x[1])<.80 or x[4]>.35 or x[3]>.40 or value<.92:continue
                options.append((value,n,old))
        chosen={}
        for score,n,old in options:
            if score<.70:continue
            # Mutual best, with a margin on both sides. A tie is a new ID.
            if any(other>score-.12 and (j==n or k==old) and (j,k)!=(n,old)
                   for other,j,k in options):continue
            chosen[n]=old
        return chosen

    def update(self,t,size,rows,events,obs,live=None):
        if self.size!=size or not 0<t-self.last<=1.5:self.reset()
        self.last=t
        self.size=size
        seen={r['track_id'] for r in rows}
        live=seen if live is None else seen|set(live)
        self.paths={n:h for n,h in self.paths.items() if t-h[-1][0]<=MAX_GAP}
        joins=self.choose(t,live,obs)
        for n,old in joins.items():
            self.alias[n]=self.alias.get(old,old)
            del self.paths[old]
            self.until[n]=t+.8
        for row in rows:
            n=row['track_id']
            if n in obs:
                box,v,human,state=obs[n]
                path=self.paths.setdefault(n,deque(maxlen=6))
                if path and t-path[-1][0]>.46:path.clear()
                path.append((t,box,v,human))
                if self.until.get(n,-1)>=t:row['reacquired']=True
                votes=self.votes.setdefault(n,deque(maxlen=4))
                if votes and t-votes[-1][0]>.4:votes.clear()
                if state is not None and len(path)>=5 and row['label']==WATER:
                    score=self.weights.score(self.weights.swim,activity(state,path))
                    votes.append((t,score))
                    if (len(votes)>=3 and score>=.72 and state[1]>=.50 and
                        sum(s>=.78 for _,s in votes)>=3 and t-votes[0][0]>=.23):
                        row['swim_motion']=True
                elif row['label']!=WATER:votes.clear()
            else:
                self.paths.pop(n,None)
                self.votes.pop(n,None)
            row['track_id']=self.alias.get(n,n)
        self.remap(events)
        self.alias={n:v for n,v in self.alias.items() if n in live or n in self.paths}
        self.votes={n:v for n,v in self.votes.items() if n in self.paths}
        self.until={n:v for n,v in self.until.items() if t<=v}
        return rows,events

    def remap(self,events):
        for event in events:
            if 'track_id' in event:
                n=event['track_id']
                event['track_id']=self.alias.get(n,n)
