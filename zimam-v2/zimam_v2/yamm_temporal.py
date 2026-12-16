"""Y04. Causal track descriptors, in body-relative coordinates. No identity data."""
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import hashlib
from uuid import uuid4

import cv2
import numpy as np
from .yamm import WaterReview, DISTRESS

HASH = "937f97b98eeb235662431f92f307f36dcf4dcfab7a0321f12ce2695d2be37ba5"
SIGNAL = "Repeated reach"
STILL = "Low movement"
WATER = "Person in water"
SIZE = 48
u,v = np.meshgrid(np.arange(SIZE,dtype=np.float32)-23.5,np.arange(SIZE,dtype=np.float32)-23.5)
r = np.hypot(u,v)
BAND = r>=22
ROI = r<=19
PRIOR = np.clip((22-r)/6,0,1)

@dataclass
class View:
    time: float
    side: float
    gray: np.ndarray
    weight: np.ndarray
    pose: np.ndarray
    axis: np.ndarray
    score: float

def observe(t,frame,box,score,minimum=32):
    h,w=frame.shape[:2]
    a,b,c,d=box
    side=max((c-a)*w,(d-b)*h)
    x,y=(a+c)*w/2,(b+d)*h/2
    if side<minimum or min(x,y,w-x,h-y)<side*.48:
        return None
    scale=side*1.48/SIZE
    M=np.float32([[scale,0,x-scale*23.5],[0,scale,y-scale*23.5]])
    crop=cv2.warpAffine(frame,M,(SIZE,SIZE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE)
    crop=cv2.GaussianBlur(crop,(3,3),.8)
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    # Estimate water colour and variation from an outer annulus only.
    delta=crop.astype(np.float32)-np.median(crop[BAND],axis=0).astype(np.float32)
    energy=np.sqrt(np.mean(delta**2,axis=2))
    noise=max(4.,float(np.median(energy[BAND])))
    peak=float(np.percentile(energy[ROI],96))
    if peak<max(noise*1.7,10.):return None
    mask=np.clip((energy-1.6*noise)/max(10.,.52*peak),0,1)*PRIOR
    mass=mask.sum()
    if mass<22:return None
    px=(u*mask).sum()/mass
    py=(v*mask).sum()/mass
    dx,dy=u-px,v-py
    xx=(dx*dx*mask).sum()/mass
    xy=(dx*dy*mask).sum()/mass
    yy=(dy*dy*mask).sum()/mass
    angle=.5*np.arctan2(2*xy,xx-yy)
    axis=np.array([np.cos(angle),np.sin(angle)],np.float32)
    proj=dx*axis[0]+dy*axis[1]
    trans=dy*axis[0]-dx*axis[1]
    spread=np.hypot(xx-yy,2*xy)/(xx+yy+1)
    ext=np.sqrt(xx+yy)
    wings=(mask*np.clip((np.abs(trans)-4)/5,0,1)).sum()/mass
    ends=(mask*np.clip((np.abs(proj)-7)/5,0,1)).sum()/mass
    skew=abs((proj**3*mask).sum()/mass)/(ext**3+1)
    pose=np.array([spread,wings,ends,skew,ext/16,mass/1024],np.float32)
    return View(t,side,gray,mask,pose,axis,score)

def change(a,b):
    # Both patches are recentered by the detector. Subtract the core's
    # residual translation from limb flow, avoiding raw UAV displacement.
    flow=cv2.calcOpticalFlowFarneback(a.gray,b.gray,None,.5,2,9,2,5,1.1,0)
    core=(r<=8)&(a.weight>.28)
    if core.sum()<8:core=r<6
    flow-=np.median(flow[core],axis=0)
    speed=np.minimum(9,np.hypot(flow[:,:,0],flow[:,:,1]))/(6*max(.08,b.time-a.time))
    wt=a.weight
    proj=u*a.axis[0]+v*a.axis[1]
    total=wt.sum()
    avg=(speed*wt).sum()/total
    outer=wt*np.clip((r-5)/6,0,1)
    flex=(speed*outer).sum()/(outer.sum()+2)
    uneven=abs((speed*outer*np.sign(proj)).sum())/((speed*outer).sum()+2)
    fast=(wt*(speed>2)).sum()/total
    axis_change=1-abs(a.axis@b.axis)
    return np.array([avg,flex,uneven,fast,axis_change],np.float32)

class History:
    """Short rolling window sampled at no more than 8 Hz, isolated per person."""
    def __init__(self):
        self.items=deque(maxlen=19)
        self.flows=deque(maxlen=18)
    def push(self,view):
        if self.items:
            old=self.items[-1]
            dt=view.time-old.time
            if dt<.12:return None
            if dt>.44 or not .52<view.side/old.side<1.92:
                self.items.clear()
                self.flows.clear()
            else:self.flows.append(change(old,view))
        self.items.append(view)
        while view.time-self.items[0].time>2.42:
            self.items.popleft()
            self.flows.popleft()
        if len(self.items)<9 or view.time-self.items[0].time<1.6:return None
        pose=np.stack([f.pose for f in self.items])
        motion=np.stack(self.flows)
        # Repeated changes of extension and their reversals over ordered time.
        dif=np.diff(pose,axis=0)
        diff=np.abs(dif).mean(axis=0)
        turn=np.maximum(0,-dif[1:]*dif[:-1]).mean(axis=0)**.5
        drift=np.abs(pose[0]-pose[-1])/(np.abs(dif).sum(axis=0)+.03)
        feat=np.concatenate((pose.mean(0),pose.std(0),diff,turn,drift,
                             motion.mean(0),motion.std(0),np.max(motion,0)))
        return feat

def joint(x,X):
    delta=np.linalg.norm(np.diff(X,axis=0),axis=1)
    return np.r_[x,delta.mean(),delta.std(),np.linalg.norm(X.std(0)),X.mean(0)]

def water_score(X,W,bias):
    logits=X@W+bias
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    other=exp[:,0]/exp.sum(1)
    return float(1.-other.mean())

class Classifier:
    def __init__(self,path,verifier):
        self.verifier=verifier
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH:
                raise ValueError("Unexpected Y04 motion model")
            f.seek(0)
            with np.load(f,allow_pickle=False) as pack:
                for k,shape in (("mu",(816,)),("scale",(816,)),("W",(816,3)),("bias",(3,))):
                    z=pack[k]
                    if z.shape!=shape or not np.isfinite(z).all():raise ValueError("Invalid Y04 arrays")
                    setattr(self,k,z)
                if (self.scale<=0).any() or list(pack["labels"])!=["swim_or_other","reach","still"]:
                    raise ValueError("Invalid Y04 classes")
    def predict(self,history,x):
        from .yamm_verify import encode
        views=[v for v in history.items if getattr(v,"crop",None) is not None]
        if len(views)<3:return (1.,0.,0.)
        new=[v for v in views if v.vector is None]
        if new:
            encoded=encode(self.verifier.net,[v.crop for v in new])
            for v,vec in zip(new,encoded):
                v.vector=vec
        X=np.stack([v.vector for v in views])
        if water_score(X,self.verifier.weight,self.verifier.bias)<.52:
            return (1.,0.,0.)
        all_features=joint(x,X)
        prob=self(all_features)
        # Repeated still poses must also have low variation across the crops.
        if all_features[47]>.49 or all_features[45]>.68:prob[2]=0.
        return prob

    def __call__(self,x):
        logits=np.clip((x-self.mu)/self.scale,-3.,3.)@self.W+self.bias
        prob=np.exp(logits-logits.max())
        return prob/prob.sum()

class Evidence:
    def __init__(self):
        self.history=History()
        self.votes=deque(maxlen=12)
        self.active=None
        self.last=-1.
    def sample(self,t,frame,row,net):
        if self.history.items and t-self.history.items[-1].time<.12:return
        view=observe(t,frame,row["box_xyxy"],row["score"])
        if view is None:return
        x=self.history.push(view)
        if len(self.history.items)==1 or t-self.history.visual_time>=.32:
            from .yamm_verify import patch
            self.history.visual_time=t
            view.crop=patch(frame,row["box_xyxy"])
            view.vector=None
        if x is None:
            self.votes.clear()
            return
        if self.votes and t-self.votes[-1][0]>.44:self.votes.clear()
        q=np.mean([v.score for v in self.history.items])
        side=np.median([v.side for v in self.history.items])
        p=net.predict(self.history,x) if q>=.36 and side>=35 else (1.,0.,0.)
        self.votes.append((t,float(p[1]),float(p[2])))
        for kind,index,minimum,duration,count in [(SIGNAL,1,.875,.32,3),(STILL,2,.75,.95,6)]:
            if self.active and self.active["label"]!=kind:continue
            vals=[]
            for vote in reversed(self.votes):
                if vote[index]<minimum:break
                vals.append(vote)
            if len(vals)<count or t-vals[-1][0]<duration:continue
            return kind,float(np.mean([v[index] for v in vals])),vals[-1][0]

    def close(self,t,kind,events):
        if self.active:
            events.append(dict(self.active,event=kind,time_s=round(t,4)))
            self.active=None

class BehaviorReview:
    """Y03 stays authoritative for distress. Y04 adds distinct human-review requests."""
    evidence_type=Evidence
    route="behavior_y04"
    def __init__(self,model):
        self.model=model
        self.base=WaterReview()
        self.by_id={}
    def observe_rows(self,t,detections,frame):
        return self.base.step(t,detections)

    def step(self,t,detections,frame):
        gap=t-self.base.last>1.5
        rows,events=self.observe_rows(t,detections,frame)
        for n,state in list(self.by_id.items()):
            if gap or n not in self.base.tracks or t-state.last>.75:
                state.close(t,"source_gap" if gap else "evidence_lost",events)
                del self.by_id[n]
            elif state.active and t-state.active["last_seen_s"]>6.:
                state.close(t,"evidence_lost",events)
        observed={row["track_id"]:row["box_xyxy"] for row in rows if row["label"]==WATER}
        for row in rows:
            n=row["track_id"]
            if row["label"]!=WATER or self.base.tracks[n].opened:
                if n in self.by_id:
                    self.by_id.pop(n).close(t,"evidence_lost",events)
                continue
            state=self.by_id.setdefault(n,self.evidence_type())
            state.last=t
            result=state.sample(t,frame,row,self.model)
            if result:
                kind,score,first=result
                fresh=not state.active
                if fresh:
                    from .core import iou
                    # Only suppress overlapping, co-observed proposals. No
                    # global quiet period that might hide a second swimmer.
                    if any(s.active and other in observed and
                           iou(row["box_xyxy"],observed[other])>.32
                           for other,s in self.by_id.items() if other!=n):
                        continue
                if fresh:
                    state.active=dict(event="review_requested",source="desktop",module="yamm",
                        case_id=uuid4().hex,track_id=n,label=kind,route=self.route,
                        time_s=round(t,4),first_seen_s=round(first,4))
                state.active=dict(state.active,last_seen_s=round(t,4),score=score,box_xyxy=row["box_xyxy"])
                if fresh:events.append(dict(state.active))
            if state.active and t-state.active["last_seen_s"]<=.44:
                row.update(label=state.active["label"],score=state.active["score"],confirmed=True)
        return rows,events

    def finish(self):
        events=self.base.finish()
        for state in self.by_id.values():state.close(self.base.last,"source_ended",events)
        self.by_id.clear()
        return events
