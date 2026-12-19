"""A01. RGB wilderness SAR candidate boxes and temporary, per-video review IDs."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

PERSON = "SAR person"
ANIMAL = "SAR animal"
SHA256 = "274c4687cf03e89c0558a4a7891b1178e4b11f947aaac61a29cec8c5b17bf1f8"
MIN_PERSON = 0.35
KEEP_PERSON = 0.12
MIN_ANIMAL = .40
SIZE = 960

def image_size(frame, base=SIZE):
    # Keep detail on HD sources. Avoid enlarging a tiny feed to 1280.
    return 1280 if max(frame.shape[:2]) >= 1400 else base


def load(path, device):
    from ultralytics import YOLO
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Invalid A01 checksum")
    model = YOLO(str(path), task="detect")
    if model.names != {0: "person", 1: "animal"}:
        raise ValueError("Invalid A01 classes")
    return model


def _one_view(model, frame, device, low=None, base=SIZE):
    cutoff = min(KEEP_PERSON, MIN_ANIMAL) if low is None else low
    result = model.predict(frame, conf=cutoff, imgsz=image_size(frame,base),
                           iou=.45, max_det=120, device=device, verbose=False,
                           agnostic_nms=True, half=device=="cuda")[0]
    h, w = frame.shape[:2]
    output = []
    for x, y, r, b, score, kind in result.boxes.data.cpu().tolist():
        if low is None and score < (KEEP_PERSON if kind == 0 else MIN_ANIMAL):
            continue
        coords = [max(0., min(1., a/d)) for a,d in zip((x,y,r,b),(w,h,w,h))]
        if coords[0] < coords[2] and coords[1] < coords[3]:
            output.append(dict(label=PERSON if kind==0 else ANIMAL, score=score,
                               box_xyxy=coords))
    return output


@dataclass
class Track:
    uid: int
    start: float
    last: float
    box: list
    score: float
    hits: int = 1
    last_strong: float = 0.
    sent: bool = False
    vx: float = 0.
    vy: float = 0.

    def event(self, typ, now):
        return dict(event=typ, label=PERSON, score=self.score, box_xyxy=self.box.copy(),
                    time_s=now, track_id=self.uid, case_id=f"A01-{self.uid}",
                    first_seen_s=self.start, last_seen_s=self.last, route="athar_rgb")


def geometry(box):
    a,b,c,d=box
    return (a+c)/2, (b+d)/2, max(c-a,d-b)


def distance(track, box, now):
    x,y,s=geometry(track.box)
    xx,yy,ss=geometry(box)
    ratio=max(s,ss)/max(min(s,ss),.00001)
    if ratio>2.65:
        return math.inf
    dt=min(.5,now-track.last)
    shift=math.hypot(xx-x-track.vx*dt,yy-y-track.vy*dt)
    gap=min(shift,math.hypot(xx-x,yy-y)*1.12)
    limit=min(.095,max(.014,max(s,ss)*.95)+.035*dt)
    return gap/limit+.18*math.log(ratio)


class Search:
    """Animals never trigger a request. Missing tracks are never drawn."""
    def __init__(self):
        self.tracks={}
        self.serial=0
        self.last=None

    def step(self, stamp, detections):
        if not math.isfinite(stamp) or stamp<0 or (self.last is not None and stamp<=self.last):
            raise ValueError("Non-monotonic source")
        self.last=stamp
        events=[]
        for uid,t in list(self.tracks.items()):
            if stamp-t.last>1.6:
                if t.sent:
                    events.append(t.event("evidence_lost",stamp))
                del self.tracks[uid]
        people=[(i,r) for i,r in enumerate(detections) if r["label"]==PERSON]
        pairs=sorted((r["score"] < MIN_PERSON, distance(t,r["box_xyxy"],stamp),i,uid)
                     for i,r in people for uid,t in self.tracks.items())
        match={}
        used=set()
        for weak,cost,i,uid in pairs:
            if cost>1:
                continue
            if i not in match and uid not in used:
                match[i]=uid
                used.add(uid)
        visible=[]
        for i,row in people:
            if row["score"] < MIN_PERSON:
                if i not in match or not self.tracks[match[i]].sent:
                    continue
                # Weak evidence can bridge short confidence dips only for a
                # previously requested track, never create a new alert.
                if stamp - self.tracks[match[i]].last_strong > .70:
                    continue
            visible.append(row)
            box=row["box_xyxy"]
            if i in match:
                t=self.tracks[match[i]]
                dt=stamp-t.last
                x,y,_=geometry(t.box)
                xx,yy,_=geometry(box)
                t.vx=.6*t.vx+.4*(xx-x)/max(.08,dt)
                t.vy=.6*t.vy+.4*(yy-y)/max(.08,dt)
                if dt>.85 and not t.sent:
                    t.hits=0
                    t.start=stamp
                t.hits+=1
                t.last,t.box,t.score=stamp,box,row["score"]
            else:
                self.serial+=1
                t=Track(self.serial,stamp,stamp,box,row["score"])
                self.tracks[t.uid]=t
            if row["score"] >= MIN_PERSON:
                t.last_strong=stamp
            if not t.sent and t.hits>=2 and stamp-t.start>=.09:
                t.sent=True
                events.append(t.event("review_requested",stamp))
            row.update(track_id=t.uid,confirmed=t.sent)
        return visible + [row for row in detections if row["label"] == ANIMAL],events

    def finish(self):
        events=[t.event("source_ended",self.last) for t in self.tracks.values() if t.sent]
        self.tracks.clear()
        return events


def merge_tiles(parts, width, height):
    """Unproject overlapping views and suppress duplicate candidates at seams."""
    hits=[]
    for x,y,w,h,rows in parts:
        for row in rows:
            a,b,c,d=row['box_xyxy']
            coords=[(x+a*w)/width,(y+b*h)/height,(x+c*w)/width,(y+d*h)/height]
            hits.append(dict(row,box_xyxy=coords))
    kept=[]
    for row in sorted(hits,key=lambda r:-r['score']):
        a,b,c,d=row['box_xyxy']
        area=(c-a)*(d-b)
        for previous in kept:
            l,u,r,v=previous['box_xyxy']
            inter=max(0,min(r,c)-max(l,a))*max(0,min(v,d)-max(u,b))
            other=(r-l)*(v-u)
            if inter>.58*min(area,other) or inter>.4*(area+other-inter):
                break
        else:
            kept.append(row)
            if len(kept)==120:
                break
    return kept


def predict(model, frame, device, low=None, base=SIZE):
    h,w=frame.shape[:2]
    if max(h,w)<=2304:
        return _one_view(model,frame,device,low,base)
    # A full 4K feed needs more pixels per subject. Run four bounded passes,
    # including a central overlap for subjects on either of the dividing lines.
    tw,th=math.ceil(.56*w),math.ceil(.56*h)
    parts=[]
    for y in (0,h-th):
        for x in (0,w-tw):
            crop=frame[y:y+th,x:x+tw]
            parts.append((x,y,tw,th,_one_view(model,crop,device,low,base)))
    return merge_tiles(parts,w,h)
