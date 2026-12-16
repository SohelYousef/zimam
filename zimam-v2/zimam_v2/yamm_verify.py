"""Y03 visual check of ambiguous distress candidates. Human review remains mandatory."""
from pathlib import Path
import hashlib
from .core import Detection, iou
from .yamm import DISTRESS, SCORE
from .sadeem_patches import visual, DINO_SHA
VERIFIER_SHA = "cefc12186719cf3d9fb2a5b1ddd3cffa8fbfebb79579a1463dec1a516519a5d3"
MIN_SCORE = .15

def patch(frame,box):
    import cv2
    h,w = frame.shape[:2]
    a,b,c,d = box
    side = max(24,1.55*max((c-a)*w,(d-b)*h))
    x,y = (a+c)*w/2,(b+d)*h/2
    roi = frame[max(0,int(y-side/2)):min(h,int(y+side/2)+1),
                max(0,int(x-side/2)):min(w,int(x+side/2)+1)]
    return cv2.resize(roi,(140,140),interpolation=cv2.INTER_LINEAR)

def encode(net,crops):
    import numpy as np
    import torch
    from torch.nn import functional as F
    x=torch.from_numpy(np.stack(crops)[...,::-1].copy()).to(next(net.parameters()).device)
    x=x.float().permute(0,3,1,2)/255.
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        out=net(x).last_hidden_state
        grid=out[:,1:].reshape(-1,10,10,384)
        center=grid[:,2:8,2:8].mean((1,2))
        return torch.cat([F.normalize(out[:,0]),F.normalize(center)],dim=1).cpu().numpy()

def adjusted(score,votes,large=False):
    # The crop classifier may reduce an ambiguous score, never create a new alarm.
    if score>=.90 and (not large or float(votes[0])<.95):
        return score
    other=max(0.,(float(votes[0])-.55)/.45)
    swim=max(0.,(float(votes[2])-.60)/.40)
    return score*(1.-.84*other-.40*swim)

def fuse(detections):
    """Combine duplicate proposals only within the distress class, before review."""
    final=[d for d in detections if d.label!=DISTRESS and d.score>=SCORE]
    groups=[]
    for d in sorted((d for d in detections if d.label==DISTRESS and d.score>=MIN_SCORE),
                    key=lambda d:-d.score):
        g=max(groups,key=lambda g:iou(g[0].box,d.box),default=None)
        if g and iou(g[0].box,d.box)>=.40:
            g.append(d)
        else:
            groups.append([d])
    for g in groups:
        if g[0].score<SCORE:
            continue
        total=sum(d.score for d in g)
        box=tuple(min(1.,sum(d.score*d.box[j] for d in g)/total) for j in range(4))
        final.append(Detection(DISTRESS,g[0].score,box))
    return final

def image_size(frame):
    return 1024 if max(frame.shape[:2])>=1500 else 512

def broad(box):
    a,b,c,d=box
    return (c-a)*(d-b)>=.20

class Verifier:
    def __init__(self,path,dino,device):
        import numpy as np
        with Path(path).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=VERIFIER_SHA:
                raise ValueError("Unexpected water verifier")
        with np.load(path,allow_pickle=False) as pack:
            if str(pack["backbone"])!=DINO_SHA or pack["W"].shape!=(768,3):
                raise ValueError("Bad water verifier")
            self.weight,self.bias=pack['W'],pack['bias']
        self.net=visual(dino,device)

    def filter(self,frame,detections):
        import numpy as np
        detections=fuse(detections)
        uncertain=[i for i,d in enumerate(detections) if d.label==DISTRESS and (d.score<.90 or broad(d.box))]
        out=list(detections)
        for start in range(0,len(uncertain),24):
            ids=uncertain[start:start+24]
            features=encode(self.net,[patch(frame,out[i].box) for i in ids])
            logits=features@self.weight+self.bias
            exp=np.exp(logits-logits.max(axis=1,keepdims=True))
            for i,prob in zip(ids,exp/exp.sum(axis=1,keepdims=True)):
                det=out[i]
                out[i]=Detection(DISTRESS,adjusted(det.score,prob,broad(det.box)),det.box)
        return [d for d in out if d.score>=SCORE]
