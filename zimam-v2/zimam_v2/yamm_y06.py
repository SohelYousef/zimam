"""Y06. Additional distant-swimmer proposals and track-level reach evidence."""
from collections import deque
import numpy as np
from .core import iou
from .yamm_temporal import WATER,SIGNAL,BehaviorReview
from .yamm_y05 import Water05, CausalEvidence, probabilities, shift, similarity
from .yamm_reach import describe,cut,features
from .yamm_verify import encode,patch

MIN_HEAT=.46

def additional(locator,verifier,frame):
    if frame.shape[1]<1400 or frame.shape[0]<700:return []
    proposed=[d for d in locator.batch([frame])[0] if d.score>=MIN_HEAT][:6]
    if not proposed:return []
    return list(zip(proposed,encode(verifier.net,[patch(frame,d.box) for d in proposed]),strict=True))

def combine(net,proposals,extra,t):
    ctx=net.ctx
    records=ctx.classify(proposals)
    known=[d.box for d,_,_ in records if d.label==WATER and d.score>=.25]
    previous=net.pending if 0<t-net.stamp<.46 else []
    net.pending=[]
    net.stamp=t
    # Do not let a small head or hand split an existing full-body track.
    large=[b for b in known if max(b[2]-b[0],(b[3]-b[1])*.56)>.031]
    large.extend(tr.obs.box for tr in net.base.tracks.values()
                 if tr.obs.label==WATER and t-tr.last<=.5 and
                 max(tr.obs.box[2]-tr.obs.box[0],(tr.obs.box[3]-tr.obs.box[1])*.56)>.031)
    for d,vec in extra:
        if any(shift(b,d.box)<1.12 for b in large):continue
        if d.score<MIN_HEAT or any(iou(b,d.box)>.18 or shift(b,d.box)<.57 for b in known):continue
        bg,human,animal=probabilities(vec@ctx.W+ctx.b)
        if animal>=.45 or human<.12:continue
        near=any(tr.obs.label==WATER and t-tr.last<=.5 and
                 (tr.affinity(t,d)>0 or shift(tr.obs.box,d.box)<.83) and
                 similarity(net.base.appearance[n],vec)>.58
                 for n,tr in net.base.tracks.items() if n in net.base.appearance)
        if d.score>=.56 and human>=.78:
            net.pending.append((d.box,vec))
        if not near and not (d.score>=.56 and human>=.78 and any(
                shift(b,d.box)<.84 and similarity(v,vec)>.67 for b,v in previous)):continue
        if near and d.score<.54 and human<.38:continue
        records.append((d,vec,float(human)))
        known.append(d.box)
    return records

class ArmEvidence(CausalEvidence):
    def __init__(self):
        super().__init__()
        self.sequence=deque(maxlen=18)
        self.decisions=deque(maxlen=6)
    def sample(self,t,frame,row,net):
        old=super().sample(t,frame,row,net)
        if frame.shape[1]<1400 or frame.shape[0]<700:return old
        box=tuple(row['box_xyxy'])
        h,w=frame.shape[:2]
        side=max((box[2]-box[0])*w,(box[3]-box[1])*h)
        if not 16<=side<=78:return old
        seq=self.sequence
        if seq and t-seq[-1][0]<.12:return old
        if seq and (t-seq[-1][0]>.46 or not .46<side/seq[-1][2]<2.15):
            seq.clear();self.decisions.clear()
        vec,human=net.base.current[box]
        seq.append((t,describe(cut(frame,box)),side,human,vec))
        while seq and t-seq[0][0]>2.60:seq.popleft()
        x=features(seq)
        if x is None:
            self.decisions.clear()
            return old
        score=net.motion.score(x)
        quality=np.mean([v[3] for v in seq])
        # A core that stays elongated is common in swimming. Require
        # changing lateral spread and several views closer to the reach class.
        mu=np.mean([v[4] for v in list(seq)[-13:]],axis=0)
        sims=net.ctx.proto@(mu/max(1e-8,np.linalg.norm(mu)))
        cls=net.ctx.classes[int(np.argmax(sims))]
        # A top-down reach can look very different from an oblique reach.
        refs=net.motion.reference@(mu/max(1e-8,np.linalg.norm(mu)))
        overhead=max(refs[:2])>=.91 and max(refs[:2])-max(refs[2:])>.01
        distant=np.median([v[2] for v in seq])<=w*.026
        plausible=distant and (overhead or (cls==1 and x[0]<.51 and x[15]>.04))
        self.decisions.append((t,score,plausible))
        n=row["track_id"]
        if old or (self.active and self.active["label"]!=SIGNAL):return old
        if quality<.61 or len(self.decisions)<4:return None
        votes=list(self.decisions)[-4:]
        if t-votes[0][0]<.40 or min(q[1] for q in votes)<.72 or sum(q[2] for q in votes)<3:return None
        if not self.active:
            for m,(when,label,last,prior) in net.recent.items():
                if label!=SIGNAL:continue
                if m==n:return None
                if m in net.seen:
                    if iou(net.seen[m],box)>.27:return None
                elif t-when<=2.4 and shift(last,box)<.86 and similarity(vec,prior)>.72:return None
            net.recent[n]=(t,SIGNAL,box,vec)
        return SIGNAL,float(np.mean([q[1] for q in votes])),votes[0][0]

class Water06(Water05):
    evidence_type=ArmEvidence
    route="behavior_y06"
    def __init__(self,ctx,motion):
        super().__init__(ctx)
        self.model.motion=motion
        self.model.pending=[]
        self.model.stamp=-1.
    def step(self,t,proposals,frame,extra=()):
        records=combine(self.model,proposals,extra,t)
        return BehaviorReview.step(self,t,records,frame)
    def finish(self):
        self.model.pending.clear()
        return super().finish()
