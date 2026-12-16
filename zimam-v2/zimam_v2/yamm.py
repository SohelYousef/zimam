"""YAMM Y02. Local, short-lived motion tracks for review, never a safety verdict."""
from dataclasses import dataclass
from math import hypot, isfinite
from uuid import uuid4

from .core import Detection, LABELS, iou

SIZE = 512
SCORE = .25
DISTRESS = "Person drowning"


def center(box):
    a,b,c,d = box
    return (a+c)/2, (b+d)/2


@dataclass
class Track:
    number: int
    last: float
    obs: Detection
    velocity: tuple = (0.,0.)
    hits: int = 0
    start: float = 0.
    signal: Detection | None = None
    seen: float = -1.
    peak: float = 0.
    opened: bool = False
    case: str = ""

    def affinity(self, t, obs):
        if (self.obs.label == "Boat") != (obs.label == "Boat"):
            return 0.
        old = self.obs.box
        dt = min(t-self.last, .45)
        dx,dy = self.velocity
        expected = tuple(v+dt*q for v,q in zip(old,(dx,dy,dx,dy)))
        box = obs.box
        overlap = max(iou(old,box), iou(expected,box))
        x,y = center(box)
        u,v = center(expected)
        scale = max(.01,expected[2]-expected[0],expected[3]-expected[1])
        dist = hypot(x-u,y-v)/scale
        ratio = (box[2]-box[0])*(box[3]-box[1])/((old[2]-old[0])*(old[3]-old[1]))
        if not .25 <= ratio <= 4 or (overlap < .12 and dist > .48):
            return 0.
        return .7*overlap+.3/(1+dist)

    def update(self, t, obs):
        x,y = center(obs.box)
        u,v = center(self.obs.box)
        dt = max(.03,t-self.last)
        self.velocity = tuple(.45*a+.55*b/dt for a,b in zip(self.velocity,(x-u,y-v)))
        self.last,self.obs = t,obs

    def event(self, kind, t):
        return dict(event=kind, source="desktop", module="yamm", track_id=self.number,
                    case_id=self.case, label=DISTRESS, score=self.signal.score,
                    box_xyxy=list(self.signal.box), time_s=round(t,4),
                    first_seen_s=round(self.start,4), last_seen_s=round(self.seen,4))


class WaterReview:
    """Assign one observation per track. Only observed boxes are drawn."""
    def __init__(self):
        self.tracks = {}
        self.number = 0
        self.last = -1.
        self.closed = False

    def accepts(self, d):
        return d.score >= SCORE

    def affinity(self, tr, t, d):
        return tr.affinity(t,d)

    def step(self, t, detections):
        if self.closed or not isfinite(t) or t < 0 or t <= self.last:
            raise ValueError("Invalid water sample time")
        if any(d.label not in LABELS["yamm"] for d in detections):
            raise ValueError("Unknown observation")
        gap = t-self.last > 1.5
        self.last = t
        events,rows,obs = [],[],[]
        for n,tr in list(self.tracks.items()):
            if tr.opened and (gap or t-tr.seen > 2.):
                events.append(tr.event("source_gap" if gap else "evidence_lost",t))
                tr.opened = False
                tr.hits = 0
            if gap or (not tr.opened and t-tr.last > .75):
                del self.tracks[n]
        # Never discard a possible distress box in favour of a swimmer label.
        for d in sorted(detections,key=lambda d:(d.label != DISTRESS,-d.score)):
            if not self.accepts(d):
                continue
            if d.label != "Boat" and any(o.label != "Boat" and iou(o.box,d.box)>.8 for o in obs):
                continue
            obs.append(d)
        pairs = [(self.affinity(tr,t,d),n,i) for i,d in enumerate(obs)
                 for n,tr in self.tracks.items() if t-tr.last <= .75]
        used,match = set(),{}
        for a,n,i in sorted(pairs,reverse=True):
            if a>0 and n not in used and i not in match:
                used.add(n)
                match[i] = self.tracks[n]
        for i,d in enumerate(obs):
            tr = match.get(i)
            if tr is None:
                self.number += 1
                tr = self.tracks[self.number] = Track(self.number,t,d)
            else:
                tr.update(t,d)
            if d.label == DISTRESS:
                if not tr.opened and (not tr.hits or t-tr.seen > .55):
                    tr.hits,tr.start,tr.peak = 0,t,0.
                    tr.case = uuid4().hex
                tr.hits += 1
                tr.seen,tr.signal = t,d
                tr.peak = max(d.score,tr.peak)
                # Retain the former ~2/3-second span for weak evidence at higher sampling rates.
                duration = .30 if tr.peak >= .40 else .65
                if not tr.opened and tr.hits >= 3 and t-tr.start >= duration:
                    tr.opened = True
                    events.append(tr.event("review_requested",t))
            elif not tr.opened:
                tr.hits = 0
            rows.append(dict(label=d.label,score=d.score,box_xyxy=list(d.box),
                             track_id=tr.number,confirmed=d.label==DISTRESS and tr.opened))
        for tr in self.tracks.values():
            if tr.last != t and not tr.opened:
                tr.hits = 0
        return rows,events

    def finish(self):
        if self.closed:
            return []
        self.closed = True
        return [tr.event("source_ended",self.last) for tr in self.tracks.values() if tr.opened]
