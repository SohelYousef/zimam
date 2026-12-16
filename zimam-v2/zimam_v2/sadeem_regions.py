"""Optional proposals for human inspection. Isolated from S06 review decisions."""
from pathlib import Path

from .sadeem_data import sha
from .sadeem_materials import NAMES
from .sadeem_scene import MOBILE_SHA, mobile

REGION_SHA = "5fb2c39a3cd6f37f4eaf2384e01fb6ae0cab01e450c043a1728e4726139e0fca"


def proposals():
    import numpy as np
    boxes = []
    for w, h, nx, ny in ((1,.9,1,2),(1,.56,1,4),(1,.32,1,6),(1,.19,1,9),
                         (.8,.70,2,3),(.63,.52,4,4),(.42,.6,5,4),(.48,.3,5,6),
                         (.32,.38,6,6),(.26,.20,7,8),(.16,.29,8,7),(.15,.14,9,10)):
        for x in np.linspace(0, 1-w, nx):
            for y in np.linspace(0, 1-h, ny):
                boxes.append((x,y,min(1,x+w),min(1,y+h)))
    return np.array(boxes, dtype="float32")


def features(net, frames, boxes):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torchvision.ops import roi_align
    device = next(net.parameters()).device
    rgb = np.stack([cv2.resize(f,(512,352),interpolation=cv2.INTER_AREA)
                    for f in frames])[...,::-1].copy()
    x = torch.from_numpy(rgb).to(device).float().permute(0,3,1,2)/255
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor(
        [.229,.224,.225])[None,:,None,None]
    b = torch.as_tensor(boxes, device=device)
    indexes = torch.arange(len(frames),device=device).repeat_interleave(b.size(1))
    b = b.flatten(0,1)
    channels = []
    for idx, layer in enumerate(net):
        x = layer(x)
        if idx not in (6,12,16):
            continue
        h,w = x.shape[-2:]
        rois = torch.cat([indexes[:,None].float(),b*x.new_tensor([w,h,w,h])],1)
        pooled = roi_align(x,rois,(1,1),sampling_ratio=4,aligned=True).flatten(1)
        global_avg = x.mean((2,3))[indexes]
        channels.extend([F.normalize(pooled,dim=1),.45*F.normalize(global_avg,dim=1),
                         .55*F.normalize(pooled-global_avg,dim=1)])
    wh = b[:,2:]-b[:,:2]
    return torch.cat([*channels,.28*b,.45*wh],1)


def extract(net,frames,boxes):
    import torch
    with torch.no_grad():
        return features(net,frames,boxes)


def classify(scores,boxes,threshold):
    from .core import iou
    result = []
    for j in scores.max(1).values.argsort(descending=True).tolist():
        index = int(scores[j].argmax())
        score = float(scores[j,index])
        if score < threshold:
            break
        if index == len(NAMES):
            continue
        box = boxes[j].tolist()
        if any(iou(box,d['box'])>.30 for d in result):
            continue
        result.append(dict(label=NAMES[index],score=score,box=box))
        if len(result) == 3:
            break
    return result


class RegionModel:
    def __init__(self, path: Path, device="cpu"):
        if sha(path) != REGION_SHA:
            raise ValueError("Region checkpoint mismatch")
        import torch
        payload = torch.load(path,map_location="cpu",weights_only=True)
        if payload["backbone"] != MOBILE_SHA or tuple(payload["names"]) != NAMES:
            raise ValueError("Unknown region model")
        self.net = mobile(payload["visual"],device)
        self.weight = payload["weight"].to(device)
        self.bias = payload["bias"].to(device)
        self.threshold = payload["threshold"]
        self.boxes = proposals()

    def predict(self, frames):
        import numpy as np
        import torch
        with torch.inference_mode():
            f = features(self.net,frames,np.stack([self.boxes]*len(frames)))
            scores = (f@self.weight.T+self.bias).softmax(1).cpu()
            return [classify(s,self.boxes,self.threshold) for s in scores.chunk(len(frames))]
