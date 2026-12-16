"""Y08. Multi-view reach check on an existing swimmer track, supplementary to Y07."""
from collections import deque
import numpy as np
from .core import iou
from .yamm_y05 import shift,similarity
from .yamm_y07 import Water07,Early,bright
from .yamm_temporal import SIGNAL
from .yamm_angles import describe_window

def metrics(seq,net):
    seg=list(seq)[-11:]
    values=describe_window(seg)
    if values is None:return None
    x,_=values
    dyn,vis=net.angles.scores(values)
    return (float(dyn),float(vis),float(np.mean([s[3] for s in seg])),
            float(np.median([s[2] for s in seg])),float(x[11]),float(x[13]),
            float(x[56]),float(x[71]),float(x[67]))

def supports(row,width,glare=False):
    dyn,vis,quality,size,axis,span,center,relative,change=row
    return (size<=.031*width and quality>=.60 and dyn>=(.75 if glare else .70) and vis>=(.55 if glare else .60)
            and axis>=.07 and span>=.03 and center>=.03 and relative>=.009)

class MultiView(Early):
    def __init__(self):
        super().__init__()
        self.reaches=deque(maxlen=4)

    def sample(self,t,frame,row,net):
        previous=super().sample(t,frame,row,net)
        if not self.sequence or self.sequence[-1][0]!=t or frame.shape[1]<1400 or frame.shape[0]<700:
            self.reaches.clear()
            return previous
        if self.active and self.active['label']!=SIGNAL:
            self.reaches.clear()
            return previous
        result=metrics(self.sequence,net)
        if result is None:
            self.reaches.clear()
            return previous
        if self.reaches and (t-self.reaches[-1][0]>.37 or t<=self.reaches[-1][0]):
            self.reaches.clear()
        ok=supports(result,frame.shape[1],bright(frame,row['box_xyxy']))
        self.reaches.append((t,ok,float(np.sqrt(result[0]*result[1]))))
        if previous:return previous
        n=row['track_id']
        box=tuple(row['box_xyxy'])
        vec=self.sequence[-1][4]
        if not ok or len(self.reaches)<4 or sum(v[1] for v in self.reaches)<3:
            return None
        votes=[v for v in self.reaches if v[1]]
        if t-votes[0][0]<.22:return None
        if not self.active:
            for m,(when,label,last,prior) in net.recent.items():
                if label!=SIGNAL:continue
                if m==n:return None
                if m in net.seen:
                    if iou(net.seen[m],box)>.27:return None
                elif t-when<=2.4 and shift(last,box)<.86 and similarity(vec,prior)>.72:return None
            net.recent[n]=(t,SIGNAL,box,vec)
        return SIGNAL,float(np.mean([v[2] for v in votes])),votes[0][0]

class Water08(Water07):
    evidence_type=MultiView
    route='behavior_y08'
    def __init__(self,ctx,motion,fast,angles):
        super().__init__(ctx,motion,fast)
        self.model.angles=angles
