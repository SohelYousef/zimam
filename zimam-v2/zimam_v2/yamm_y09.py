"""A causal motion path after local reflection suppression, plus edge association."""
from collections import deque
import numpy as np
from .core import iou
from .yamm_y05 import LinkedWater,probabilities,shift,similarity
from .yamm_y06 import combine
from .yamm_y07 import restore
from .yamm_y08 import Water08,MultiView
from .yamm_burst import prepare,motion
from .yamm_temporal import SIGNAL,WATER,BehaviorReview

def same_edge(a,b):
    return any(max(u,v)<=.028 for u,v in zip((a[0],a[1],1-a[2],1-a[3]),(b[0],b[1],1-b[2],1-b[3])))

class AlongEdge(LinkedWater):
    def affinity(self,tr,t,d):
        val=super().affinity(tr,t,d)
        if val>0 or d.label!=WATER or tr.obs.label!=WATER or t-tr.last>.56:return val
        if tr.number not in self.appearance or not same_edge(d.box,tr.obs.box):return 0.
        score=similarity(self.current[d.box][0],self.appearance[tr.number])
        if score<.76:return 0.
        a=tr.obs.box
        dx,dy=tr.velocity
        p=tuple(x+y*(t-tr.last) for x,y in zip(a,(dx,dy,dx,dy)))
        gap=min(shift(p,d.box),shift(a,d.box))
        ratio=(a[2]-a[0])*(a[3]-a[1])/((d.box[2]-d.box[0])*(d.box[3]-d.box[1]))
        if not .30<ratio<3.3 or gap>1.72:return 0.
        return .12*score/(1+gap)

def add_edges(net,t,records,candidates):
    existing=[d.box for d,_,_ in records if d.label==WATER and d.score>=.25]
    for d,v in candidates:
        if d.label!=WATER or d.score<.47:continue
        if any(iou(d.box,b)>.14 or shift(b,d.box)<.67 for b in existing):continue
        _,human,animal=probabilities(v@net.ctx.W+net.ctx.b)
        if animal>=.25 or human<.54:continue
        recent=any(0<t-tr.last<=.54 and tr.obs.label==WATER and tr.number in net.base.appearance and
            similarity(net.base.appearance[tr.number],v)>.66 and shift(tr.obs.box,d.box)<1.7
            for tr in net.base.tracks.values())
        if not recent and (d.score<.69 or human<.80):continue
        records.append((d,v,float(human)))
        existing.append(d.box)

def short_metrics(seq,net):
    desc=motion(seq)
    if desc is None:return None
    x,_=desc
    dyn,vis=net.burst.scores(desc)
    seg=list(seq)[-7:]
    return float(dyn),float(vis),float(np.mean([s[3] for s in seg])),float(np.median([s[2] for s in seg])),float(x[11]),float(x[13]),float(x[56]),float(x[68]),float(x[0])

def strong(z,glint,w):
    dyn,vis,human,side,axis,span,change,contrast,elong=z
    return (dyn>=(.78 if glint else .71) and vis>=(.69 if glint else .75) and human>=.67 and side<=w*.033 and
            change>.024 and axis>=.078 and span>.020 and elong<.65)

class Intermittent(MultiView):
    def __init__(self):
        super().__init__()
        self.short=deque(maxlen=5)
        self.light=deque(maxlen=7)
        self.last_sample=-1.
    def sample(self,t,frame,row,net):
        if frame.shape[1]<1400 or frame.shape[0]<700:return super().sample(t,frame,row,net)
        if t-self.last_sample>.4:
            self.short.clear()
            self.light.clear()
        clean,glint=prepare(frame,row['box_xyxy'])
        self.last_sample=t
        self.light.append(glint)
        n=row['track_id']
        prior=net.recent.get(n)
        old=super().sample(t,clean,row,net)
        if old and old[0]!=SIGNAL:return old
        if not self.sequence or self.sequence[-1][0]!=t or (self.active and self.active['label']!=SIGNAL):
            self.short.clear()
            return old
        values=short_metrics(self.sequence,net)
        if values is None:
            self.short.clear()
            return old
        hot=np.mean(self.light)>=.032
        good=strong(values,hot,frame.shape[1])
        self.short.append((t,good,float(np.sqrt(values[0]*values[1]))))
        # Keep a reminder alive only for that observed swimmer while the reach
        # evidence continues. No new request can originate from this soft vote.
        dyn,vis,q,size,axis,span,change,contrast,elong=values
        if prior and prior[1]==SIGNAL and q>=.63 and dyn>=.43 and vis>=.58 and axis>.06 and span>.015:
            net.recent[n]=(t,SIGNAL,tuple(row['box_xyxy']),self.sequence[-1][4])
        if old:return old
        if len(self.short)<3 or not good:return None
        votes=[v for v in self.short if v[1] and t-v[0]<=.72]
        if len(votes)<3 or t-votes[0][0]<.23:return None
        box=tuple(row['box_xyxy']);vec=self.sequence[-1][4]
        if not self.active:
            for m,(when,label,last,v) in net.recent.items():
                if label!=SIGNAL:continue
                if m==n:return None
                if m in net.seen:
                    if iou(net.seen[m],box)>.27:return None
                elif t-when<=2.4 and shift(last,box)<.86 and similarity(vec,v)>.72:return None
            net.recent[n]=(t,SIGNAL,box,vec)
        return SIGNAL,float(np.mean([v[2] for v in votes])),votes[0][0]

class Water09(Water08):
    evidence_type=Intermittent
    route='behavior_y09'
    def __init__(self,ctx,reach,fast,angles,burst):
        super().__init__(ctx,reach,fast,angles)
        self.base=AlongEdge()
        self.model.base=self.base
        self.model.burst=burst
    def step(self,t,proposals,frame,extra=(),boundary=()):
        records=combine(self.model,proposals,extra,t)
        if frame.shape[1]>=1400 and frame.shape[0]>=700:
            records=restore(self.model,t,frame,records,extra)
            add_edges(self.model,t,records,boundary)
        return BehaviorReview.step(self,t,records,frame)
