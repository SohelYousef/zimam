"""Optional S04 patch verifier. Learn from training crops with a frozen backbone."""
import csv
import json
from pathlib import Path
from .sadeem_data import sha
from .video import S04_SHA

LABELS=("fire_smoke","fog","steam","dust","background")
LAYERS=(4,6,9)
CONTEXT_SHA="ecd143ccd70aba36494dd16ca686bd1e158f9deb5173a0a49d06c6e122fb8324"


def context(frame,box):
    import cv2
    h,w=frame.shape[:2]
    x,y,r,b=box
    cx,cy=(x+r)*w/2,(y+b)*h/2
    side=max(2.,.14*min(w,h),1.9*max((r-x)*w,(b-y)*h))
    def span(mid,limit):
        length=min(round(side),limit)
        pos=max(0,min(round(mid-length/2),limit-length))
        return slice(pos,pos+length)
    roi=frame[span(cy,h),span(cx,w)]
    return cv2.resize(roi,(224,224),interpolation=cv2.INTER_AREA if side>224 else cv2.INTER_LINEAR)


def embed(model,tiles):
    """Keep the detector predictor configuration untouched."""
    import torch
    import numpy as np
    net=model.model
    if net.training:
        raise ValueError("Frozen inference model required")
    output=[]
    with torch.inference_mode():
        for i in range(0,len(tiles),24):
            rgb=np.stack(tiles[i:i+24])[...,::-1].copy()
            tensor=torch.from_numpy(rgb).to(next(net.parameters()).device)
            batch=tensor.permute(0,3,1,2).contiguous().float()/255
            result=net(batch,embed=list(LAYERS))
            output.append(torch.stack(result).cpu().numpy())
    return np.vstack(output).astype(np.float64)


def samples(data,part,meta):
    import cv2
    out=[]
    with (data/"manifest.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        if row["split"]!=part:
            continue
        key,name=row["source_id"],row["name"]
        img=cv2.imread(str(data/part/"images"/(name+".jpg")))
        labels=(data/part/"labels"/(name+".txt")).read_text("ascii").splitlines()
        if labels:
            for label in labels:
                _,x,y,w,h=map(float,label.split())
                out.append((context(img,(x-w/2,y-h/2,x+w/2,y+h/2)),0,key))
        else:
            kind=meta.get(key,{}).get("kind")
            if key=="G01":
                kind="fog"
            code=LABELS.index(kind) if kind in LABELS[1:4] else 4
            # Background labels only indicate the type of source, not a pixel mask.
            for x,y,d in ((.5,.5,.5),(.25,.45,.12),(.5,.4,.18),(.75,.55,.12),(.5,.65,.25)):
                out.append((context(img,(x-d/2,y-d/2,x+d/2,y+d/2)),code,key))
    return out


def normalize(x,mean,scale):
    import numpy as np
    z=np.clip((x-mean)/scale,-4,4)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)


def fit(root,model):
    from collections import Counter
    import numpy as np
    from .sadeem_s04 import validate_run
    summary=validate_run(root)
    meta=json.loads((root/"sources.json").read_bytes())
    train=samples(root/"data","train",meta)
    val=samples(root/"data","valid",meta)
    a,b=[embed(model,[r[0] for r in rows]) for rows in (train,val)]
    y=np.array([r[1] for r in train])
    vy=np.array([r[1] for r in val])
    mean=a.mean(axis=0)
    scale=np.maximum(a.std(axis=0),1e-5)
    x=normalize(a,mean,scale)
    # Balanced ridge regression, with equal total weight per binary class.
    weights=np.where(y==0,.5/np.mean(y==0),.5/np.mean(y!=0))
    targets=np.eye(len(LABELS))[y]
    targets[:,0]=2*targets[:,0]-1
    w=x.T*weights
    params=np.linalg.solve(w@x+np.eye(x.shape[1]),w@targets)
    scores=normalize(b,mean,scale)@params
    cutoff=min(0.,float(np.quantile(scores[vy==0,0],.1)))
    info=dict(parent=S04_SHA,manifest=summary["manifest_sha256"],layers=LAYERS,cutoff=cutoff,
              train=Counter(LABELS[r[1]] for r in train),validation=Counter(LABELS[r[1]] for r in val),
              kept_positive=int((scores[vy==0,0]>=cutoff).sum()),kept_background=int((scores[vy!=0,0]>=cutoff).sum()))
    print(info,flush=True)
    with (root/"context.json").open("x",encoding="utf8") as stream:
        json.dump(dict(**info,mean=mean.tolist(),scale=scale.tolist(),params=params.tolist()),stream,allow_nan=False)


class Verifier:
    def __init__(self,model,path):
        import numpy as np
        if sha(Path(path))!=CONTEXT_SHA:
            raise ValueError("Wrong context filter")
        data=json.loads(Path(path).read_bytes())
        if data["parent"]!=S04_SHA or data["layers"]!=list(LAYERS):
            raise ValueError("Context filter incompatible with this backbone")
        self.mean,self.scale,self.params=(np.array(data[k]) for k in ("mean","scale","params"))
        self.cutoff=data["cutoff"]
        self.model=model

    def screen(self,frame,selected):
        import numpy as np
        if not selected:
            return [],[]
        feats=embed(self.model,[context(frame,d.box) for d in selected])
        scores=normalize(feats,self.mean,self.scale)@self.params
        keep,trace=[],[]
        for d,row in zip(selected,scores,strict=True):
            ok=bool(row[0]>=self.cutoff)
            if ok:
                keep.append(d)
            trace.append(dict(box=d.box,confidence=round(d.score,5),keep=ok,margin=round(float(row[0]-self.cutoff),5),
                              similar_background=LABELS[1+int(np.argmax(row[1:]))] if not ok else None))
        return keep,trace


if __name__=="__main__":
    import argparse
    from .video import load_model
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    args=cli.parse_args()
    net=load_model("sadeem",args.work/"finetune/weights/best.pt",s04=True)
    net.model.to(args.device).eval().fuse(verbose=False)
    fit(args.work,net)
