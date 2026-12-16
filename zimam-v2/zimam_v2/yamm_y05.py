"""Y05. Distant-person association and marine context for the Y04 behavior stream."""
from pathlib import Path
import hashlib
from math import hypot
import numpy as np
from .core import Detection, iou
from .yamm import WaterReview, SCORE, DISTRESS, center
from .yamm_temporal import WATER, SIGNAL, STILL, BehaviorReview, Evidence, observe, joint
from .yamm_verify import adjusted, broad, encode, fuse, patch

HASH="4700e25a48cbe665fa6dd734aef963c0dbf2fa176b988e99397028f304eabbc4"
LOW=.075

def probabilities(logits):
    exp=np.exp(logits-np.max(logits,axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)

class Context:
    def __init__(self,path,temporal):
        self.temporal=temporal
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=HASH:
                raise ValueError("Unexpected Y05 context model")
            f.seek(0)
            with np.load(f,allow_pickle=False) as data:
                shapes={"W":(768,3),"b":(3,),"actW":(816,3),"actb":(3,),
                        "scale":(816,),"proto":(12,768),"classes":(12,)}
                for k,shape in shapes.items():
                    x=data[k]
                    if x.shape!=shape or not np.isfinite(x).all():
                        raise ValueError("Bad Y05 arrays")
                    setattr(self,k,x)
                if (self.scale<=0).any() or set(self.classes)!={0,1,2}:raise ValueError("Bad Y05 labels")

        self.verifier=temporal.verifier

    def decide(self,x,features):
        z=joint(x,features)
        base=self.temporal(z)
        extra=probabilities(np.clip((z-self.temporal.mu)/self.scale,-3.,3.)@self.actW+self.actb)
        prob=.55*base+.45*extra
        # A large change contradicts the low-motion cue.
        if z[47]>.49 or z[45]>.68:prob[2]=0.
        # Avoid promoting an unfamiliar moving silhouette just because the other
        # two logits are lower. Compare to the nearest positive video prototype.
        sims=self.proto@(z[48:]/max(1e-8,np.linalg.norm(z[48:])))
        support=max(sims[self.classes==1])
        if support<.82 or extra[0]>.40:prob[1]=0.
        still=max(sims[self.classes==2])
        if still<.72 or still+.025<max(sims):prob[2]=0.
        return prob

    def candidates(self,frame,raw):
        stable=fuse([d for d in raw if d.score>=.15])
        small=sorted((d for d in raw if d.label==WATER and LOW<=d.score<SCORE),
                     key=lambda d:-d.score)[:12]
        proposals=stable+small
        ids=[j for j,d in enumerate(proposals) if d.label in (DISTRESS,WATER)]
        embeddings={}
        for start in range(0,len(ids),32):
            indices=ids[start:start+32]
            features=encode(self.verifier.net,[patch(frame,proposals[j].box) for j in indices])
            embeddings.update(zip(indices,features))
        return [(d,embeddings.get(j)) for j,d in enumerate(proposals)]

    def detail(self,frame,raw):
        """Keep a bounded set of small water proposals from the optional pass."""
        h,w=frame.shape[:2]
        selected=[]
        for d in raw:
            l,t,r,b=d.box
            if d.label==WATER and d.score>=.09 and 14<=max((r-l)*w,(b-t)*h)<=96:
                selected.append(d)
                if len(selected)==10:break
        if not selected:return []
        features=encode(self.verifier.net,[patch(frame,d.box) for d in selected])
        return list(zip(selected,features,strict=True))

    def classify(self,proposals):
        result=[]
        for d,vec in proposals:
            if d.label==DISTRESS:
                # The original Y03 distress path is independent of motion and animal filtering.
                if d.score<.90 or broad(d.box):
                    votes=probabilities(vec@self.verifier.weight+self.verifier.bias)
                    d=Detection(DISTRESS,adjusted(d.score,votes,broad(d.box)),d.box)
                if d.score>=SCORE:result.append((d,None,1.))
            elif d.label==WATER:
                background,person,marine=probabilities(vec@self.W+self.b)
                if marine>=.50 or background>.94:continue
                if d.score>=SCORE and person<.32:continue
                result.append((d,vec,float(person)))
            else:result.append((d,None,1.))
        return result

def similarity(a,b):
    return float(np.clip(np.dot(a,b)*.5,0,1))

def shift(a,b):
    x,y=center(a);u,v=center(b)
    return hypot(x-u,y-v)/max(.006,a[2]-a[0],a[3]-a[1])

class LinkedWater(WaterReview):
    def __init__(self):
        super().__init__()
        self.appearance={}
        self.current={}
    def accepts(self,d):
        return d.label==WATER or super().accepts(d)
    def affinity(self,tr,t,d):
        raw=tr.affinity(t,d)
        if d.label!=WATER or tr.obs.label!=WATER or tr.number not in self.appearance:return raw
        vec=self.current[d.box][0]
        sim=similarity(self.appearance[tr.number],vec)
        if raw>0:return raw*(.65+.35*sim)
        a=tr.obs.box
        if max(a[2]-a[0],a[3]-a[1])>.13 or t-tr.last>.54 or sim<.73:return 0.
        dx,dy=tr.velocity
        pred=tuple(v+q*min(t-tr.last,.45) for v,q in zip(a,(dx,dy,dx,dy)))
        ratio=(d.box[2]-d.box[0])*(d.box[3]-d.box[1])/((a[2]-a[0])*(a[3]-a[1]))
        dist=min(shift(pred,d.box),shift(a,d.box))
        if .33<=ratio<=3. and dist<.96:return .23*sim/(1.+dist)
        return 0.

    def link(self,t,records,frame):
        h,w=frame.shape[:2]
        accepted=[];now={}
        for d,vec,human in sorted(records,key=lambda item:-item[0].score):
            if d.label!=WATER:
                accepted.append(d)
                continue
            l,b,r,u=d.box
            size=max((r-l)*w,(u-b)*h)
            if d.score<SCORE:
                if size<15 or size>122 or human<.74:continue
                supported=any(t-tr.last<=.42 and tr.obs.label==WATER and
                              (shift(tr.obs.box,d.box)<.88 or tr.affinity(t,d)>0)
                              for tr in self.tracks.values())
                if not supported and human<.93:continue
            if any(iou(old,d.box)>.43 or shift(old,d.box)<.22 for old in now):continue
            accepted.append(d);now[d.box]=(vec,human)
        self.current=now
        rows,events=self.step(t,accepted)
        for row in rows:
            if row["label"]==WATER:
                n=row["track_id"];vec=now[tuple(row["box_xyxy"])][0]
                self.appearance[n]=vec
        self.appearance={n:v for n,v in self.appearance.items() if n in self.tracks}
        return rows,events

class CausalEvidence(Evidence):
    def sample(self,t,frame,row,net):
        H=self.history
        if H.items and t-H.items[-1].time<.12:return
        box=tuple(row['box_xyxy'])
        vec,quality=net.base.current[box]
        view=observe(t,frame,box,row["score"],minimum=22)
        if view is None:return
        x=H.push(view)
        view.quality=quality
        view.aspect=np.log((box[2]-box[0])/(box[3]-box[1]))
        if len(H.items)==1 or t-H.visual_time>=.32:
            H.visual_time=t
            view.vector=vec
        if x is None:
            self.votes.clear()
            return
        if self.votes and t-self.votes[-1][0]>.44:self.votes.clear()
        q=np.mean([v.quality for v in H.items])
        scores=np.mean([v.score for v in H.items])
        side=np.median([v.side for v in H.items])
        vectors=[v.vector for v in H.items if hasattr(v,'vector')]
        p=(1.,0.,0.)
        if q>=.67 and scores>=.19 and side>=24 and len(vectors)>=3:
            p=net.ctx.decide(x,np.stack(vectors))
            # Require visible changes of silhouette or sustained limb flow.
            if np.std([v.aspect for v in H.items])<.115 and x[31]<1.25:p[1]=0.
        self.votes.append((t,float(p[1]),float(p[2])))
        for kind,index,minimum,duration,count in [(SIGNAL,1,.89,.48,4),(STILL,2,.75,.95,6)]:
            if self.active and self.active["label"]!=kind:continue
            vals=[]
            for vote in reversed(self.votes):
                if vote[index]<minimum:break
                vals.append(vote)
            if len(vals)>=count and t-vals[-1][0]>=duration:
                if not self.active:
                    n=row["track_id"]
                    for m,(when,label,last,old) in net.recent.items():
                        if label!=kind:continue
                        if m==n:return
                        # Require overlap for two live IDs. For a recently lost ID
                        # also compare visual features and relative displacement.
                        if m in net.seen:
                            if iou(net.seen[m],box)>.27:return
                        elif t-when<=2.4 and shift(last,box)<.86 and similarity(vec,old)>.72:
                            return
                    net.recent[n]=(t,kind,box,vec)
                return kind,float(np.mean([v[index] for v in vals])),vals[-1][0]

class Water05(BehaviorReview):
    evidence_type=CausalEvidence
    route="behavior_y05"
    def __init__(self,ctx):
        from types import SimpleNamespace
        super().__init__(None)
        self.base=LinkedWater()
        self.model=SimpleNamespace(ctx=ctx,base=self.base,recent={})
    def observe_rows(self,t,records,frame):
        if t-self.base.last>1.5:self.model.recent.clear()
        for n,(when,*_) in list(self.model.recent.items()):
            if t-when>15.:del self.model.recent[n]
        rows,events=self.base.link(t,records,frame)
        self.model.seen={r['track_id']:tuple(r['box_xyxy']) for r in rows if r['label']==WATER}
        for n,box in self.model.seen.items():
            state=self.by_id.get(n)
            if state and state.active and t-state.active['last_seen_s']<.6:
                self.model.recent[n]=(t,state.active['label'],box,self.base.current[box][0])
        return rows,events
    def step(self,t,proposals,frame):
        return super().step(t,self.model.ctx.classify(proposals),frame)
    def finish(self):
        events=super().finish()
        self.model.recent.clear()
        self.base.current.clear()
        self.base.appearance.clear()
        return events
