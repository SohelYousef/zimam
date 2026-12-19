"""A02 wilderness search. Score the current pixels, keep short-lived temporal evidence.
No projected-only person boxes. No state persists across input streams."""
from dataclasses import dataclass
from pathlib import Path
import math
import hashlib

from .athar_a01 import PERSON, ANIMAL, geometry, merge_tiles

SHA256 = "d7635c423382db2a77fd1e00767d867a45f64b6b933f62344532ccc66e75428a"
MIN_PERSON = .32

def threshold_for(frame):
    return .40 if max(frame.shape[:2])>2304 else MIN_PERSON

MIN_ANIMAL = .40
FLOOR = .11
SIZE = 960
DETAIL = 1536
LIFT = False

def load(path, device):
    from ultralytics import YOLO
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Invalid A02 checksum")
    model=YOLO(str(path),task="detect")
    if model.names!={0:"person",1:"animal"}:
        raise ValueError("Invalid A02 class mapping")
    from . import athar_a01
    return model,athar_a01.load(Path(path).with_name("athar-a01.pt"),device)


def shadow_view(frame):
    import cv2, numpy as np
    # Mild shadow lift, white point fixed. Never mix frames into the detector.
    lut=(np.power(np.arange(256,dtype=np.float32)/255,.74)*255+.5).astype(np.uint8)
    return cv2.LUT(frame,lut)


def one_view(model,frame,device,size):
    result=model.predict(frame, conf=FLOOR, iou=.45, max_det=120, imgsz=size,
                         agnostic_nms=True, half=device=="cuda",device=device,verbose=False)[0]
    h,w=frame.shape[:2]
    found=[]
    for x,y,r,b,score,c in result.boxes.data.cpu().tolist():
        if c and score<MIN_ANIMAL:
            continue
        coords=[max(0.,min(1.,a/d)) for a,d in zip((x,y,r,b),(w,h,w,h))]
        if coords[0]<coords[2] and coords[1]<coords[3]:
            found.append(dict(label=PERSON if c==0 else ANIMAL,score=score,box_xyxy=coords))
    return found


def fuse(scout,prior,alpha=.5,penalty=.65):
    """Match boxes once. Keep support from one detector at reduced confidence."""
    def overlap(a,b):
        x,y,r,d=a
        l,t,u,v=b
        area=max(0,min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))
        return area/max(1e-12,(r-x)*(d-y)+(u-l)*(v-t)-area)
    a=[r for r in scout if r['label']==PERSON]
    b=[r for r in prior if r['label']==PERSON and r['score']>=.12]
    pairs=sorted(((overlap(x["box_xyxy"],y["box_xyxy"]),i,j) for i,x in enumerate(a) for j,y in enumerate(b)),reverse=True)
    used=set()
    seen=set()
    people=[]
    for ratio,i,j in pairs:
        if ratio<.32:
            break
        if i in used or j in seen:
            continue
        x,y=a[i],b[j]
        sx,sy=x["score"]*alpha,y["score"]*(1-alpha)
        coords=[(s*sx+t*sy)/(sx+sy) for s,t in zip(x["box_xyxy"],y["box_xyxy"])]
        people.append(dict(label=PERSON,score=sx+sy,box_xyxy=coords))
        seen.add(j)
        used.add(i)
    for group,skip in [(a,used),(b,seen)]:
        for i,r in enumerate(group):
            if i not in skip and r["score"]*penalty>=FLOOR:
                people.append(dict(r,score=r["score"]*penalty))
    animals=[r for r in scout if r['label']==ANIMAL]
    return merge_tiles([(0,0,1,1,people+animals)],1,1)

def predict(detectors,frame,device,base=SIZE,detail=DETAIL,lift=LIFT):
    model,prior=detectors
    h,w=frame.shape[:2]
    high=max(h,w)>2304
    if not high:
        from . import athar_a01
        scout=one_view(model,frame,device,1280 if max(w,h)>=1400 else base)
        return fuse(scout,athar_a01.predict(prior,frame,device))
    if lift:
        frame=shadow_view(frame)
    # Choose the grid by the long axis. 5.4K gets 3x2 windows. Overlap prevents
    # the centre of a person from being lost at a boundary.
    nx,ny=(3 if w>=4608 else 2),(3 if h>=4608 else 2)
    tw,th=math.ceil(1.11*w/nx),math.ceil(1.11*h/ny)
    parts=[]
    for j in range(ny):
        for i in range(nx):
            x=round((w-tw)*i/(nx-1));y=round((h-th)*j/(ny-1))
            rows=one_view(model,frame[y:y+th,x:x+tw],device,detail)
            parts.append((x,y,tw,th,rows))
    return merge_tiles(parts,w,h)


class Camera:
    """Robust sparse background motion, with forward/backward flow consistency."""
    def __init__(self):
        self.prev=None
        self.residual=None
        self.valid=False
        self.cut=False

    def advance(self,frame):
        import numpy as np, cv2
        h,w=frame.shape[:2]
        factor=min(1.,800/max(w,h))
        small=cv2.resize(frame,(max(1,round(w*factor)),max(1,round(h*factor))),
                         interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        prev,self.prev=self.prev,gray
        self.residual=None
        self.valid=False
        self.cut=prev is not None and prev.shape!=gray.shape
        identity=(1.,0.,0.,0.,1.,0.)
        H,W=gray.shape
        if prev is None or self.cut or min(H,W)<40:
            return identity
        raw_delta=cv2.mean(cv2.absdiff(prev,gray))[0]
        self.cut=raw_delta>50
        pts=cv2.goodFeaturesToTrack(prev,180,.016,12,blockSize=5)
        if pts is None or len(pts)<14:
            return identity
        kwargs=dict(winSize=(21,21),maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.03))
        nxt,ok,err=cv2.calcOpticalFlowPyrLK(prev,gray,pts,None,**kwargs)
        if nxt is None:
            return identity
        back,ok2,_=cv2.calcOpticalFlowPyrLK(gray,prev,nxt,None,**kwargs)
        if back is None:
            return identity
        good=(ok.ravel()>0)&(ok2.ravel()>0)&(err.ravel()<29)&(np.linalg.norm(back-pts,axis=2).ravel()<1.6)
        if int(good.sum())<12:
            return identity
        src=pts[good,0];dest=nxt[good,0]
        if np.ptp(src[:,0])<W*.26 or np.ptp(src[:,1])<H*.22:
            return identity
        M,mask=cv2.estimateAffinePartial2D(src,dest,method=cv2.RANSAC,
                                        ransacReprojThreshold=2.1,maxIters=300)
        if M is None or mask is None or mask.sum()<10 or mask.mean()<.50:
            return identity
        a,b,c,d,e,f=M.ravel()
        if not (0.82<math.hypot(a,b)<1.20 and abs(b)<.35 and abs(c)<W*.35 and abs(f)<H*.35):
            return identity
        aligned=cv2.warpAffine(prev,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        residual=cv2.absdiff(gray,aligned)
        if cv2.mean(residual)[0]>max(25.,raw_delta*.91):
            return identity
        self.residual=residual
        self.valid=True
        self.cut=False
        return float(a),float(b*H/W),float(c/W),float(d*W/H),float(e),float(f/H)

    def motion(self,box):
        import cv2
        if self.residual is None:
            return False
        h,w=self.residual.shape
        x,y,s=geometry(box)
        cx,cy=round(x*w),round(y*h)
        r=max(3,min(48,round(s*h*.58)))
        def mean(radius):
            return cv2.mean(self.residual[max(0,cy-radius):cy+radius+1,
                                          max(0,cx-radius):cx+radius+1])[0]
        inner=mean(r)
        return inner>=8 and inner>mean(3*r)*1.45+2


class DetailMotion:
    """Compare native-scale patches after compensating global and local camera shift."""
    def __init__(self):
        self.prev=None
        self.current=None
        self.prev_t=None
        self.valid=False

    def advance(self,frame,stamp,affine,usable):
        import cv2, numpy as np
        self.valid=False
        if max(frame.shape[:2])<=2304:
            self.prev=self.current=self.prev_t=None
            return
        self.prev,self.current=self.current,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        start,self.prev_t=self.prev_t,stamp
        if (not usable or self.prev is None or self.prev.shape!=self.current.shape or
                start is None or stamp-start>.48):
            return
        a,b,c,d,e,f=affine
        h,w=self.current.shape
        self.inverse=cv2.invertAffineTransform(np.array([[a,b*w/h,c*w],[d*h/w,e,f*h]],np.float64))
        self.valid=True

    def change(self,box):
        import cv2, numpy as np
        if not self.valid:
            return None
        h,w=self.current.shape
        x,y,r,b=box
        cx,cy=round(.5*(x+r)*w),round(.5*(y+b)*h)
        size=max((r-x)*w,(b-y)*h)
        if size>115:
            return None
        # Compare the central region with a ring of the same background.
        radius=max(7,min(42,round(size*.48)))
        side=max(36,3*radius)
        border=7
        px,py=np.rint(self.inverse @ [cx,cy,1.]).astype(int)
        area=side+border
        if min(px,py,w-px,h-py)<area or min(cx,cy,w-cx,h-cy)<side:
            return None
        src=self.prev[py-area:py+area,px-area:px+area]
        cur=self.current[cy-side:cy+side,cx-side:cx+side]
        # Robust alignment from the more numerous surrounding pixels.
        _,quality,_,(l,t)=cv2.minMaxLoc(cv2.matchTemplate(src,cur,cv2.TM_CCOEFF_NORMED))
        if quality<.45:
            return None
        patch=src[t:t+side*2,l:l+side*2]
        diff=cv2.absdiff(cv2.GaussianBlur(patch,(3,3),0),cv2.GaussianBlur(cur,(3,3),0))
        centre=diff[side-radius:side+radius,side-radius:side+radius]
        local=cv2.mean(centre)[0]
        ring=(cv2.sumElems(diff)[0]-cv2.sumElems(centre)[0])/(diff.size-centre.size)
        return bool(local>max(5.,1.7*ring+1.5))


@dataclass
class Trace:
    uid:int
    first:float
    last:float
    centre:tuple
    size:float
    obs:dict
    hits:int=1
    sent:bool=False
    peak:float=0.
    strong:float=-10.
    moving:int=0
    change_at:float=-10.
    vx:float=0.
    vy:float=0.

    def event(self,kind,now):
        return dict(event=kind,time_s=now,case_id=f"A02-{self.uid}",track_id=self.uid,
                    label=PERSON,score=self.obs["score"],box_xyxy=list(self.obs['box_xyxy']),
                    first_seen_s=self.first,last_seen_s=self.last,route="athar_motion")


class Search:
    def __init__(self,threshold=None):
        self.cam=Camera()
        self.native=DetailMotion()
        self.last=None
        self.serial=0
        self.tracks={}
        self.threshold=threshold

    def step(self,stamp,detections,frame):
        if not math.isfinite(stamp) or stamp<0 or (self.last is not None and stamp<=self.last):
            raise ValueError("Non-monotonic source")
        threshold=self.threshold if self.threshold is not None else threshold_for(frame)
        gap=self.last is not None and stamp-self.last>1.0
        if gap:
            self.cam=Camera()
        A,B,C,D,E,F=self.cam.advance(frame)
        self.native.advance(frame,stamp,(A,B,C,D,E,F),self.cam.valid and not gap and not self.cam.cut)
        detailed=max(frame.shape[:2])>2304
        self.last=stamp
        events=[]
        for uid,t in list(self.tracks.items()):
            if gap or self.cam.cut or stamp-t.last>1.2:
                if t.sent:
                    events.append(t.event("source_gap" if gap else "evidence_lost",stamp))
                del self.tracks[uid]
                continue
            x,y=t.centre
            t.centre=(A*x+B*y+C,D*x+E*y+F)
        people=[r.copy() for r in detections if r["label"]==PERSON and r['score']>=FLOOR]
        pairs=[]
        for i,row in enumerate(people):
            x,y,s=geometry(row["box_xyxy"])
            for uid,t in self.tracks.items():
                ratio=max(t.size,s)/max(1e-6,min(t.size,s))
                if ratio>2.9:
                    continue
                dt=min(.5,stamp-t.last)
                dx,dy=x-t.centre[0],y-t.centre[1]
                err=min(math.hypot(dx-dt*t.vx,dy-dt*t.vy),1.12*math.hypot(dx,dy))
                tol=min(.07,max(.005 if self.cam.valid else .013,.78*max(s,t.size))+.016*dt)
                cost=err/tol+.2*math.log(ratio)
                if cost<1:
                    pairs.append((cost-.12*row["score"],i,uid))
        matched={};used=set()
        for cost,i,uid in sorted(pairs):
            if i not in matched and uid not in used:
                matched[i]=uid;used.add(uid)
        visible=[]
        for i,row in enumerate(people):
            score=row['score'];box=row['box_xyxy']
            x,y,s=geometry(box)
            detail=self.native.change(box) if detailed else None
            local=detail if detail is not None else self.cam.motion(box)
            if i in matched:
                t=self.tracks[matched[i]]
                dt=stamp-t.last
                t.vx=.6*t.vx+.4*(x-t.centre[0])/max(.08,dt)
                t.vy=.6*t.vy+.4*(y-t.centre[1])/max(.08,dt)
                if dt>.47 and not t.sent:
                    t.hits=0;t.peak=0.;t.first=stamp;t.moving=0
                t.hits+=1
                t.last,t.centre,t.size,t.obs=stamp,(x,y),s,row
            else:
                self.serial+=1
                t=Trace(self.serial,stamp,stamp,(x,y),s,row)
                self.tracks[t.uid]=t
            t.peak=max(score,t.peak)
            t.moving=min(4,t.moving+1) if local else max(0,t.moving-1)
            if local:
                t.change_at=stamp
            if score>=threshold:
                t.strong=stamp
            # Repeated detections can be motionless. Independent local movement
            # permits a slightly weaker sequence, but never invents a box.
            steady=(t.hits>=2 and t.peak>=threshold and score>=.19)
            moving=t.hits>=3 and t.moving>=2 and t.peak>=threshold*.75 and score>=.18
            # Repeated high-confidence stationary subjects are still eligible.
            # A stationary weak patch no longer self-confirms by mere persistence.
            if detailed:
                steady=steady and (t.peak>=.55 or stamp-t.change_at<=.48)
            if (steady or moving) and stamp-t.first>=.09 and not t.sent:
                t.sent=True;t.strong=stamp
                events.append(t.event("review_requested",stamp))
            if t.sent and score>=threshold*.78:
                t.strong=stamp
            if score>=max(.56,threshold) or (t.sent and stamp-t.strong<=.75):
                row.update(track_id=t.uid,confirmed=t.sent)
                visible.append(row)
        return visible+[r for r in detections if r["label"]==ANIMAL],events

    def finish(self):
        events=[t.event('source_ended',self.last) for t in self.tracks.values() if t.sent]
        self.tracks.clear()
        self.native=DetailMotion()
        self.cam=Camera()
        return events
