"""SADEEM S13. Extra flame regions, local smoke/fog checks and incident grouping."""
import hashlib
import math
from pathlib import Path
from .core import iou
from .sadeem_s11 import affinity
from .sadeem_s12 import SensitiveSmoke

HEAD_SHA = "564badaeb506937fde014370f38935a17fa95bc79a825752bfa771bf2de00a13"


def pooled(grid, box):
    import numpy as np
    x, y, r, b = box
    _, h, w = grid.shape
    part = grid[:, max(0,int(y*h)):min(h,math.ceil(b*h)), max(0,int(x*w)):min(w,math.ceil(r*w))]
    v = part.mean(axis=(1,2),dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1.e-6)


def hot_regions(frame):
    """Local proposals only. Appearance and context decide which boxes are shown."""
    import cv2
    import numpy as np
    im = cv2.resize(frame,(768,432),interpolation=cv2.INTER_LINEAR)
    h,w = im.shape[:2]
    hsv = cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(0,81,170),(35,255,255))
    mask[im[:,:,1] < 43] = 0
    if cv2.countNonZero(mask) < 6:
        return []
    blobs = cv2.dilate(mask, np.ones((9,9),np.uint8))
    _,_,stats,_ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    out = []
    for x,y,a,b,size in sorted(stats[1:].tolist(),key=lambda z:-z[4])[:32]:
        if size < 105:
            break
        x1,y1,x2,y2 = max(x-1,0), max(y-1,0),min(w,x+a+1),min(h,y+b+1)
        keep = mask[y1:y2,x1:x2] > 0
        n = keep.sum()
        if n < 6:
            continue
        rgb = im[y1:y2,x1:x2][keep][:,::-1].astype(np.float32)/255
        angles = hsv[y1:y2,x1:x2][keep][:,0].astype(np.float32)/35.
        info = np.array([*rgb.mean(0), *rgb.std(0), angles.mean(), angles.std(),
                         np.mean(rgb[:,0]>.95), np.mean(angles<.34), np.mean(angles>.55),
                         n/(a*b), np.log1p(n)/10., a/w, b/h],np.float32)
        out.append(([x1/w, y1/h, x2/w, y2/h], info))
    return out


def hot_vector(grid, box, color):
    import numpy as np
    x,y,r,b = box
    context = (max(0,x-.045),max(0,y-.06),min(1,r+.045),min(1,b+.06))
    return np.concatenate([pooled(grid,context),color])


class Head:
    def __init__(self, path):
        import numpy as np
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != HEAD_SHA:
                raise ValueError("S13 weights do not match")
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                self.weights = dict(data)

    def predict(self, task, vector):
        import numpy as np
        z = self.weights
        v = (vector-z[task+"mean"])*z[task+"scale"]
        score = float(v@z[task+"coef"]+z[task+"bias"])
        return 1/(1+math.exp(-max(-24.,min(24.,score))))

    def candidates(self, frame, grid):
        rows = []
        for box, color in hot_regions(frame):
            score = self.predict("fire", hot_vector(grid, box, color))
            rows.append(dict(label="flame",score=score,box_xyxy=box,origin="s13"))
        return rows


class Motion(SensitiveSmoke):
    """Share S12's DINO pass without touching its weights or temporal state."""
    def update_regions(self, levels, *args, **kwargs):
        from .sadeem_s09 import features
        import torch
        events = super().update_regions(levels,*args,**kwargs)
        if getattr(self,"use_grid",False):
            with torch.inference_mode():
                self.grid = features(levels)[0].cpu().numpy()
        return events


def _project(box, camera):
    if not camera or "matrix" not in camera:
        return box
    (a,b,c),(d,e,f) = camera["matrix"]
    x,y,r,t = box
    points = [(a*u+b*v+c,d*u+e*v+f) for u in (x,r) for v in (y,t)]
    xs,ys = zip(*points)
    return [min(xs),min(ys),max(xs),max(ys)]


def refine(boxes, candidates):
    """Preserve independent materials. A local fog opinion cannot cancel a fire request."""
    flames = [b for b in boxes if b["label"] == "flame"]
    for row in sorted(candidates, key=lambda x:-x["score"]):
        if len(flames) >= 5:
            break
        x,y,r,b = row["box_xyxy"]
        # A weak, elongated strip or an edge graphic needs stronger evidence.
        ratio = (r-x)*16/(9*(b-y))
        interior = .2 < x+r < 1.8 and .2 < y+b < 1.8
        threshold = .82 if interior and .33 <= ratio <= 3. else .90
        if row["score"] >= threshold and not any(affinity(row["box_xyxy"],f["box_xyxy"])>.29 for f in flames):
            flames.append(row)
    result = list(flames)
    for row in boxes:
        kind, box = row["label"],row["box_xyxy"]
        if kind == "flame":
            continue
        # A weak smoke track can land on the luminous flame itself. Resolve
        # near-identical labels here without modifying S12's tracker.
        if kind == "smoke" and any(
                f["score"] >= row["score"]+.12 and iou(box,f["box_xyxy"])>=.62
                for f in flames):
            continue
        if kind == "smoke" and row.get("mist_score",0) >= .64:
            if not any(iou(box,f["box_xyxy"])>0 for f in flames):
                row = dict(label="fog",score=row["mist_score"],box_xyxy=box,origin="s13")
        if row["label"] == "fog":
            if any(other["label"]=="fog" and "s13" in (row.get("origin"),other.get("origin"))
                   and affinity(box,other["box_xyxy"])>.4 for other in result):
                continue
            if row.get("mist_score",1)<.20 and any(
                other["label"]=="smoke" and affinity(box,other["box_xyxy"])>.35
                for other in boxes):
                continue
        result.append(row)
    return result


class Incidents:
    """Track related evidence in source time. Distinct locations can alert concurrently."""
    def __init__(self):
        self.open = []
        self.pending = []
        self.seq = 0
        self.last = None
        self.flame_until = -1.

    def _flames(self, now, rows, camera):
        past = list(self.pending)
        self.pending = []
        for row in rows:
            if row["label"] != "flame" or row["score"] < .94:
                continue
            box = row["box_xyxy"]
            match = max(past,key=lambda x:affinity(_project(x[0],camera),box),default=None)
            count = 1
            if match and affinity(_project(match[0],camera),box) >= .20:
                past.remove(match)
                count = match[1]+1
            self.pending.append((box,count))
            # One supplemental early request for a continuous flame front. Do not
            # treat individual bright fragments as new alarms on every sample.
            if count >= 3 and now > self.flame_until:
                self.flame_until = now+8.
                yield dict(event="review_requested",time_s=round(now,4),label="flame",
                           box_xyxy=box,score=row["score"],route="s13_flame")
            elif now <= self.flame_until:
                self.flame_until = now+8.

    def step(self, now, rows, camera, events):
        if self.last is not None and (now<=self.last or now-self.last>1.5):
            self.pending.clear()
            self.open.clear()
            self.flame_until = -1.
        self.last = now
        self.open = [s for s in self.open if now-s["last"]<=18]
        for s in self.open:
            s["projected"] = _project(s["projected"],camera)
            nearby = [b["box_xyxy"] for b in rows if b["label"] in ("flame","smoke")]
            # Continue a case only while there is local evidence, never by time alone.
            if nearby:
                best = max(nearby,key=lambda b:affinity(s["projected"],b))
                if affinity(s["projected"],best)>.30:
                    s["projected"] = best
                    s["last"] = now
        result = []
        for e in [*events,*self._flames(now,rows,camera)]:
            if e["event"] != "review_requested":
                result.append(e)
                continue
            box = e["box_xyxy"]
            if e.get("route") != "s13_flame":
                self.flame_until = now+8.
            def match(s):
                refs = [s["projected"],s["box"]]
                return max(affinity(b,box) for b in refs)
            found = max(self.open,key=match,default=None)
            if found and match(found)>=.16:
                event = dict(e,event="incident_update",incident_id=found["id"])
                found.update(last=now,box=box,projected=box)
            else:
                self.seq += 1
                identity = f"F{self.seq}"
                self.open.append(dict(id=identity,box=box,projected=box,last=now))
                event = dict(e,incident_id=identity)
            result.append(event)
        return result


class Review:
    def __init__(self, path):
        self.head = Head(path)
        self.cases = Incidents()

    def step(self, now, frame, moving, boxes, events):
        grid = moving.grid
        checked = [dict(b,mist_score=self.head.predict("fog",pooled(grid,b["box_xyxy"])))
                   if b["label"] in ("fog","smoke") else b for b in boxes]
        rows = refine(checked,self.head.candidates(frame,grid))
        return rows,self.cases.step(now,rows,moving.trace["camera"],events)
