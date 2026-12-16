"""S05 whole-frame classification. Keep the fire detector and motion branch independent."""
from collections import Counter
from pathlib import Path
import csv
import json

from .sadeem_data import sha

LABELS = ("smoke", "fog", "steam", "dust", "clear")
MOBILE_SHA = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
S05_SHA = "ba33d3aa25bc5500ec9380be51bf7c171f3aa3d2dc4916aad31c1590a74f1377"
SCENE_SHA = "f15b76d2090b59c89703907c563fc79debb1f177f321afb88e2fc82ad131d0d5"


def training_rows(p):
    from .sadeem_s05 import TRAIN
    with (p/"data/manifest.csv").open(encoding="utf8", newline="") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        if r["split"]!="train":
            continue
        k=r["source_id"]
        label=None
        if k.startswith("uav-"):
            label=TRAIN[k[4:]][0]
        elif k.startswith("D0") and int(r["boxes"])>0:
            label="smoke"
        elif k.startswith("W") and r["name"].endswith("_crop"):
            label="smoke"
        elif k in ("P02","P11","P14"):
            label="dust"
        elif k=="P04" or (k=="G01" and r["name"] in ("G01_010","G01_032","G01_054")):
            label="fog"
        elif k in ("P07","P13","V02") or (k=="V01" and r["transform"]=="original" and
                                           r["name"] in ("V01_0165","V01_1825","V01_4463")):
            label="steam"
        elif k in ("B01","s02-C1","H02","H11") and not int(r["boxes"]):
            label="clear"
        if label:
            yield dict(source=k,scene=label,file=r["name"]+".jpg",sha256=r["sha256"])


def mobile(weights,device):
    import torch
    from torchvision.models import mobilenet_v3_large
    net=mobilenet_v3_large(weights=None)
    net.load_state_dict(weights,strict=True)
    return net.features.to(device).eval()


def features(model, visual, frames):
    import cv2
    import torch
    import numpy as np
    import torch.nn.functional as F
    from .sadeem_context import embed
    device=next(visual.parameters()).device
    with torch.inference_mode():
        tiles=[cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA) for im in frames]
        rgb=np.stack(tiles)[...,::-1].copy()
        x=torch.from_numpy(rgb).to(device).permute(0,3,1,2).contiguous().float()/255.
        mean=x.new_tensor([.485,.456,.406]).view(1,3,1,1)
        std=x.new_tensor([.229,.224,.225]).view(1,3,1,1)
        a=visual((x-mean)/std).mean((2,3))
        b=torch.as_tensor(embed(model,tiles),device=device,dtype=torch.float32)
        return torch.cat([F.normalize(a,dim=1), F.normalize(b,dim=1)],dim=1).cpu().numpy()


def fit(root,device):
    import torch
    import cv2
    import numpy as np
    from .sadeem_s05 import check,protect
    from .sadeem_compare import write
    from .sadeem_train import offline_yolo
    protect(root)
    meta=check(root)
    detector=root/"finetune/weights/best.pt"
    image_net=root/"research/mobilenet_v3_large-5c1a4163.pth"
    if sha(detector)!=S05_SHA or sha(image_net)!=MOBILE_SHA:
        raise ValueError("Wrong feature extractor")
    output=root/"scene"
    output.mkdir(exist_ok=False)
    torch.manual_seed(37)
    torch.set_num_threads(4)
    model=offline_yolo()(detector.resolve(),task="detect")
    model.model.to(device).eval().fuse(verbose=False)
    weights=torch.load(image_net,map_location="cpu",weights_only=True)
    visual=mobile(weights,device)
    records=list(training_rows(root))
    write(output/"train.json",records)
    counts=Counter(r["scene"] for r in records)
    print(counts,flush=True)
    if set(counts)!=set(LABELS):
        raise ValueError("Missing scene class")
    xs=[];targets=[]
    generator=np.random.default_rng(37)
    for i in range(0,len(records),8):
        batch=[]
        for r in records[i:i+8]:
            path=root/"data/train/images"/r["file"]
            if sha(path)!=r["sha256"]:
                raise ValueError("Changed image")
            im=cv2.imread(str(path))
            h,w=im.shape[:2]
            light=np.clip(im.astype(np.float32)*generator.uniform(.76,1.14)+
                          generator.uniform(-10,15),0,255).astype(np.uint8)
            batch.extend([im,cv2.flip(im,1),light[int(.04*h):int(.96*h),int(.04*w):int(.96*w)]])
            targets.extend([LABELS.index(r["scene"])]*3)
        xs.append(features(model,visual,batch))
    x=torch.from_numpy(np.vstack(xs))
    y=torch.tensor(targets)
    center=x.mean(0)
    scales=x.std(0).clamp_min(.012)
    x=((x-center)/scales).clamp(-4,4)
    # Fixed training schedule and inverse class frequency. No validation or test frames in fitting.
    loss_weight=1/torch.bincount(y).float()
    head=torch.nn.Linear(x.shape[1],len(LABELS))
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0025,weight_decay=.05)
    history=[]
    for epoch in range(40):
        head.train()
        optimizer.zero_grad()
        output_scores=head(torch.nn.functional.dropout(x,p=.30,training=True))
        loss=torch.nn.functional.cross_entropy(output_scores,y,weight=loss_weight,label_smoothing=.10)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    torch.save(dict(parent=S05_SHA,mobile=weights,labels=list(LABELS),center=center,
                    scales=scales,head=head.state_dict()),output/"classes.pt")
    meta=dict(parent=S05_SHA,mobile=MOBILE_SHA,manifest=meta["manifest_sha256"],
              samples=sha(output/"train.json"),scene=sha(output/"classes.pt"),
              counts=dict(counts),seed=37,epochs=40,loss=history)
    write(output/"fit.json",meta)
    print(meta["scene"],history[0],history[-1],flush=True)


class SceneModel:
    def __init__(self, detector, file, device="cpu"):
        import torch
        if sha(Path(file))!=SCENE_SHA:
            raise ValueError("Unrecognized S05 scene checkpoint")
        state=torch.load(file,map_location="cpu",weights_only=True)
        if state["parent"]!=S05_SHA or state["labels"]!=list(LABELS):
            raise ValueError("Invalid S05 labels or detector")
        self.detector=detector
        self.visual=mobile(state["mobile"],device)
        self.center,self.scales=state["center"],state["scales"]
        self.head=torch.nn.Linear(len(self.center),len(LABELS))
        self.head.load_state_dict(state["head"])
        self.head.eval()

    def classify(self, frames):
        import torch
        with torch.inference_mode():
            x=torch.from_numpy(features(self.detector,self.visual,frames))
            x=((x-self.center)/self.scales).clamp(-4,4)
            values=torch.softmax(self.head(x),dim=1)
            return [dict(zip(LABELS,row,strict=True)) for row in values.tolist()]


def describe(scores):
    """Report uncertainty without discarding independent detection evidence."""
    ordered=sorted(scores,key=scores.get,reverse=True)
    first,second=ordered[:2]
    uncertain=scores[first]<.55 or scores[first]-scores[second]<.15
    return dict(scene=first,uncertain=uncertain, scores={k:round(v,6) for k,v in scores.items()})


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("--device",choices=["cpu","cuda:0"],default="cpu")
    args=cli.parse_args()
    fit(args.work,args.device)
