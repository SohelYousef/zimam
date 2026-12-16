"""Causal motion evidence for S04. No lookahead or use of scene identity."""
from dataclasses import dataclass, replace
from math import hypot

from .core import Detection, ReviewEngine, iou

WEAK = .12
MAX_SIDE = .38


@dataclass(frozen=True)
class Change:
    local: float
    surround: float
    flow: float
    rise: float
    expansion: float

    @property
    def directional(self):
        return self.rise >= .16 or self.expansion >= .12

    @property
    def active(self):
        # A compact region should change more than its surroundings. Movement
        # alone never generates a detection. Rise is image-relative, not gravity.
        localized = self.local >= max(3.5, self.surround*1.2+1)
        return localized and (self.flow >= .28 or self.directional or self.local >= 9.0)


def compact(box):
    x,y,r,b=box
    return .00007 <= (r-x)*(b-y) <= .085 and max(r-x,b-y) <= MAX_SIDE


def remap(detection, window):
    x,y,r,b=window
    l,t,u,v=detection.box
    return Detection(detection.label,detection.score,
                     (x+l*(r-x),y+t*(b-y),min(1,x+u*(r-x)),min(1,y+v*(b-y))))


class Motion:
    """Estimate camera motion from the background, then measure plume-like local changes."""
    def __init__(self, max_gap=1.5):
        self.last=None
        self.prev=None
        self.gap=max_gap
        self.residual=None
        self.quality="start"

    def update(self, frame, now):
        import cv2
        import numpy as np
        if self.last is not None and now<=self.last:
            raise ValueError("Timestamps must increase")
        h,w=frame.shape[:2]
        scale=min(1.,512/max(w,h))
        size=(max(1,round(w*scale)),max(1,round(h*scale)))
        curr=cv2.cvtColor(cv2.resize(frame,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        prev,last=self.prev,self.last
        self.prev,self.last=curr,now
        self.residual=None
        self.quality="start"
        if prev is None or curr.shape!=prev.shape or now-last>self.gap or min(size)<48:
            return
        self.quality="unaligned"
        pts=cv2.goodFeaturesToTrack(prev,maxCorners=160,qualityLevel=.012,minDistance=7)
        if pts is None or len(pts)<10:
            return
        dst,status,err=cv2.calcOpticalFlowPyrLK(prev,curr,pts,None,winSize=(19,19),maxLevel=3)
        if dst is None:
            return
        ok=((status.ravel()==1)&(err.ravel()<24))
        if ok.sum()<10:
            return
        matrix,mask=cv2.estimateAffinePartial2D(pts[ok],dst[ok],method=cv2.RANSAC,
                                                ransacReprojThreshold=1.8,maxIters=300)
        if matrix is None or mask.sum()<9 or mask.mean()<.52:
            return
        if not .90<hypot(*matrix[:,0])<1.10 or hypot(*matrix[:,2])>max(size)*.15:
            return
        warped=cv2.warpAffine(prev,matrix,size,borderMode=cv2.BORDER_REPLICATE)
        valid=cv2.warpAffine(np.full_like(prev,255),matrix,size)>250
        if valid.mean()<.76:
            return
        delta=curr.astype(np.int16)-warped.astype(np.int16)
        offset=float(np.median(delta[::4,::4]))
        diff=np.abs(delta.astype(np.float32)-offset)
        diff[~valid]=0
        if float(diff.mean())>19 or abs(offset)>36:
            self.quality="cut"
            return
        self.quality="aligned"
        self.aligned=np.clip(warped.astype(np.float32)+offset,0,255).astype(np.uint8)
        self.residual=cv2.GaussianBlur(diff,(5,5),0)
        self.valid=valid
        self.shift=hypot(*matrix[:,2])/max(size)
        self.cache={}

    def measure(self,box):
        import cv2
        import numpy as np
        if self.residual is None or not compact(box):
            return None
        if box in self.cache:
            return self.cache[box]
        h,w=self.residual.shape
        l,t,r,b=box
        x,y,x2,y2=int(l*w),int(t*h),min(w,int(r*w)+1),min(h,int(b*h)+1)
        if x2-x<3 or y2-y<3 or self.valid[y:y2,x:x2].mean()<.97:
            return None
        pad=max(9,round(max(x2-x,y2-y)*.38))
        u,v=max(0,x-pad),max(0,y-pad)
        roi=np.s_[v:y2+pad,u:x2+pad]
        inside=np.s_[y-v:y2-v,x-u:x2-u]
        surround=self.valid[roi].copy()
        surround[inside]=False
        ring=self.residual[roi][surround]
        if ring.size<12:
            return None
        local=float(np.percentile(self.residual[y:y2,x:x2],92))
        baseline=float(np.percentile(ring,65))
        flow=cv2.calcOpticalFlowFarneback(self.aligned[roi],self.prev[roi],None,
                                          .5,2,11,2,5,1.1,0)
        dx,dy=(flow[inside]-np.median(flow[surround],axis=0)).transpose(2,0,1)
        speed=float(np.percentile(np.hypot(dx,dy),75))
        rise=float(-np.median(dy))
        cy,cx=dy.shape[0]//2,dx.shape[1]//2
        expansion=float((np.median(dx[:,cx:])-np.median(dx[:,:cx])+
                         np.median(dy[cy:])-np.median(dy[:cy]))/2)
        signal=Change(*(round(z,3) for z in (local,baseline,speed,rise,expansion)))
        self.cache[box]=signal
        return signal

    def window(self):
        """One detail pass on a changing patch, only when the camera is nearly steady."""
        import cv2
        import numpy as np
        if self.residual is None or self.shift>.03:
            return None
        a=self.residual
        h,w=a.shape
        small=cv2.blur(a,(11,11))
        large=cv2.blur(a,(55,55))
        strength=small-1.12*large
        strength[:int(.08*h)]=0
        strength[int(.92*h):]=0
        strength[:,:int(.05*w)]=0
        strength[:,int(.95*w):]=0
        y,x=np.unravel_index(strength.argmax(),strength.shape)
        if strength[y,x] < 2.75:
            return None
        midx=float(np.clip(x/w,.21,.79))
        midy=float(np.clip(y/h,.225,.775))
        return midx-.21,midy-.225,min(1,midx+.21),min(1,midy+.225)


def crop(frame,window):
    h,w=frame.shape[:2]
    x,y,r,b=window
    x,y,r,b=round(x*w),round(y*h),round(r*w),round(b*h)
    return frame[y:b,x:r], (x/w,y/h,r/w,b/h)


def choose(motion, detections, detail, threshold):
    primary=[d for d in detections if d.score>=threshold]
    selections=primary.copy()
    trace=[]
    floor=WEAK+max(0,threshold-.35)
    extra=[(d,"motion") for d in detections if floor<=d.score<threshold]
    extra.extend((d,"detail") for d in detail if d.score>=max(.23,floor))
    for det,kind in sorted(extra,key=lambda pair:pair[0].score,reverse=True):
        if not compact(det.box) or any(iou(det.box,s.box)>.22 for s in selections):
            continue
        evidence=motion.measure(det.box)
        if evidence and evidence.active:
            selections.append(det)
            trace.append(dict(kind=kind,confidence=round(det.score,5),box=det.box,**vars(evidence)))
    return selections,trace


def directional_only(selected, trace):
    """Apply a stricter rule only to extra candidates after duplicate removal."""
    excluded={tuple(row["box"]) for row in trace if not Change(
        *(row[k] for k in ("local","surround","flow","rise","expansion"))).directional}
    return ([d for d in selected if tuple(d.box) not in excluded],
            [row for row in trace if tuple(row["box"]) not in excluded])


class Assisted:
    """Feed qualified, unaltered scores to the standard persistence rule."""
    def __init__(self, engine):
        if engine.module!="sadeem":
            raise ValueError("Motion is only for Sadeem")
        self.threshold=engine.policy.score
        self.motion=Motion(engine.policy.max_gap_s)
        self.review=ReviewEngine(engine.module,engine.source,replace(engine.policy,score=min(WEAK,self.threshold)))
        self.review.session=engine.session

    def step(self, timestamp, detections, detail=(), *, directional=False):
        selected,trace=choose(self.motion,detections,detail,self.threshold)
        if directional:
            selected,trace=directional_only(selected,trace)
        events=self.review.step(timestamp,selected)
        return events,trace

    def finish(self,*,failed=False):
        return self.review.finish(failed=failed)
