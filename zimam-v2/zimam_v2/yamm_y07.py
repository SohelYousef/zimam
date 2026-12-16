"""Y07. Time-local proposal recovery plus an early overhead arm-motion vote."""
from collections import deque
import cv2
import numpy as np
from .yamm_temporal import WATER,SIGNAL,BehaviorReview
from .yamm_y05 import probabilities,shift,similarity
from .yamm_y06 import Water06,ArmEvidence,combine
from .yamm_fast import signature
from .core import iou

def bright(frame,box):
    h,w=frame.shape[:2]
    x=round((box[0]+box[2])*.5*w);y=round((box[1]+box[3])*.5*h)
    side=max(36,round(w*.039))
    if min(x,y,w-x,h-y)<side:return False
    roi=frame[y-side:y+side,x-side:x+side]
    values=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    # Restrict the statistic to water outside the centre of the candidate.
    r=round(side*.48)
    outer=np.count_nonzero(values>=160)-np.count_nonzero(values[side-r:side+r,side-r:side+r]>=160)
    return outer>=.026*4*(side*side-r*r)

def restore(net,t,frame,records,extras):
    """Only add a box measured in this frame, never extrapolate a hidden person."""
    previous=net.reserve if 0<t-net.reserve_time<=.39 else []
    net.reserve=[];net.reserve_time=t
    used=[d.box for d,_,_ in records if d.label==WATER and d.score>=.25]
    for det,vec in extras:
        if det.score<.54:continue
        box=det.box
        if any(shift(b,box)<.68 or iou(b,box)>.16 for b in used):continue
        if not bright(frame,box):continue
        bg,human,animal=probabilities(vec@net.ctx.W+net.ctx.b)
        if animal>=.40:continue
        belief=net.fast.recover(vec)
        if belief<.36:continue
        anchor=any(t-tr.last<=.42 and tr.obs.label==WATER and
              n in net.base.appearance and similarity(net.base.appearance[n],vec)>.58 and
              (tr.affinity(t,det)>0 or shift(tr.obs.box,box)<.76) for n,tr in net.base.tracks.items())
        if det.score>=.63 and belief>=.85:
            net.reserve.append((box,vec))
        if not anchor and not (belief>=.84 and det.score>=.63 and any(
                shift(b,box)<.75 and similarity(prior,vec)>.66 for b,prior in previous)):continue
        # The recovery classifier can restore location but must not inflate
        # the evidence the behaviour models see for a low-quality crop.
        records.append((det,vec,float(human)))
        used.append(box)
    return records

class Early(ArmEvidence):
    def __init__(self):
        super().__init__()
        self.short_votes=deque(maxlen=2)
        self.early_started=False
    def sample(self,t,frame,row,net):
        old=super().sample(t,frame,row,net)
        if old or not self.sequence or self.sequence[-1][0]!=t:return old
        if self.active and self.active["label"]!=SIGNAL:return None
        seq=list(self.sequence)[-8:]
        if len(seq)<8 or np.mean([s[3] for s in seq])<.77 or np.median([s[2] for s in seq])>.026*frame.shape[1]:
            self.short_votes.clear()
            return None
        x=signature(seq,net.motion,net.ctx)
        if x is None:
            self.short_votes.clear()
            return None
        # Require a positive contrast over two treading-water prototypes,
        # a change in silhouette and consecutive high scores.
        refs=x[76:80]
        p=net.fast.reach(x)
        # Extend only an existing same-track reminder interval, and only
        # while the overhead motion is still visible. No new case is opened
        # from this weaker evidence and separate tracks remain independent.
        n=row["track_id"]
        if (self.early_started and n in net.recent and net.recent[n][1]==SIGNAL and
            max(refs[:2])>=.90 and max(refs[:2])>max(refs[2:])+.012 and p>=.70 and
            x[13]>.075 and x[15]>.012):
            net.recent[n]=(t,SIGNAL,tuple(row["box_xyxy"]),seq[-1][4])
        if max(refs[:2])<.90 or max(refs[:2])-max(refs[2:])<.012 or x[13]<.07 or x[15]<.028 or p<.77:
            self.short_votes.clear()
            return None
        self.short_votes.append((t,p))
        if len(self.short_votes)<2 or not .12<=t-self.short_votes[0][0]<=.32:return None
        n=row["track_id"];box=tuple(row['box_xyxy']);vec=seq[-1][4]
        if not self.active:
            for m,(when,label,last,prior) in net.recent.items():
                if label!=SIGNAL:continue
                if m==n:return None
                if m in net.seen:
                    if iou(net.seen[m],box)>.27:return None
                elif t-when<=2.4 and shift(last,box)<.86 and similarity(vec,prior)>.72:return None
            net.recent[n]=(t,SIGNAL,box,vec)
            self.early_started=True
        return SIGNAL,float(np.mean([q[1] for q in self.short_votes])),self.short_votes[0][0]

class Water07(Water06):
    evidence_type=Early
    route="behavior_y07"
    def __init__(self,ctx,motion,fast):
        super().__init__(ctx,motion)
        self.model.fast=fast
        self.model.reserve=[]
        self.model.reserve_time=-1.
    def step(self,t,proposals,frame,extra=()):
        records=combine(self.model,proposals,extra,t)
        if frame.shape[1]>=1400 and frame.shape[0]>=700:
            records=restore(self.model,t,frame,records,extra)
        return BehaviorReview.step(self,t,records,frame)
    def finish(self):
        self.model.reserve.clear()
        return super().finish()
