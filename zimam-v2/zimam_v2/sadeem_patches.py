"""Optional S07 proposals. Local DINOv2 representations, independent of fire alerts."""
from .sadeem_data import sha
from .sadeem_regions import proposals as prior_grid
from .sadeem_materials import S07_NAMES as CLASSES
DINO_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
PATCH_SHA = "3f1fe3233206d9fee8c0a7190c7970f8faa49262a2d442aeaac1837c405ea20c"


def grid():
    import numpy as np
    extra = []
    for w, h, nx, ny in [(1,.42,1,5),(.8,.28,2,6),(.65,.40,4,4),(.36,.18,6,7),
                         (.56,.72,3,2),(.09,.1,10,9),(.25,.57,6,4)]:
        for x in np.linspace(0,1-w,nx):
            for y in np.linspace(0,1-h,ny):
                extra.append((x,y,min(1,x+w),min(1,y+h)))
    return np.vstack([prior_grid(), np.asarray(extra,dtype="float32")])


def visual(path, device):
    if sha(path / "model.safetensors") != DINO_SHA:
        raise ValueError("Wrong DINOv2 backbone")
    from transformers import Dinov2Model, Dinov2Config
    from safetensors.torch import load_file
    net = Dinov2Model(Dinov2Config(hidden_size=384,num_hidden_layers=12,
                                  num_attention_heads=6,image_size=518,patch_size=14))
    net.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return net.eval().to(device)


def encode(net, images):
    import cv2
    import numpy as np
    import torch
    device = next(net.parameters()).device
    rgb = np.stack([cv2.resize(im,(504,308),interpolation=cv2.INTER_AREA)
                    for im in images])[...,::-1].copy()
    x = torch.from_numpy(rgb).to(device).float().permute(0,3,1,2)/255.
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor(
        [.229,.224,.225])[None,:,None,None]
    with torch.no_grad():
        z = net(x,output_hidden_states=True)
        levels = [z.hidden_states[8],z.last_hidden_state]
        return [t[:,1:].transpose(1,2).reshape(len(images),384,22,36).contiguous() for t in levels]


def windows(levels, boxes):
    import torch
    import torch.nn.functional as F
    from torchvision.ops import roi_align
    boxes = torch.as_tensor(boxes,device=levels[0].device,dtype=torch.float32)
    ids = torch.arange(len(boxes),device=boxes.device).repeat_interleave(boxes.size(1))
    b = boxes.flatten(0,1)
    rois = torch.cat([ids[:,None].float(),b*b.new_tensor([36,22,36,22])],1)
    feat = []
    for m in levels:
        pooled = roi_align(m,rois,output_size=1,sampling_ratio=5,aligned=True).flatten(1)
        avg = m.mean((2,3))[ids]
        feat.extend([F.normalize(pooled,dim=1),.55*F.normalize(pooled-avg,dim=1),
                     .32*F.normalize(avg,dim=1)])
    feat.extend([.28*b, .48*(b[:,2:]-b[:,:2])])
    return torch.cat(feat,dim=1)


def decode(scores, boxes, threshold):
    """Keep distinct nearby phenomena separate. Merge overlapping views of one region."""
    from .core import iou
    import numpy as np
    ids = scores.argmax(1)
    top = scores.max(1)
    keep = np.flatnonzero((top>=threshold) & (ids<len(CLASSES)))
    ordered = keep[np.argsort(-top[keep])]
    output = []
    while len(ordered) and len(output)<6:
        first = ordered[0]
        related = np.asarray([ids[i]==ids[first] and iou(boxes[first],boxes[i])>.27
                              for i in ordered])
        same = ordered[related]
        coords = np.average(boxes[same],axis=0,weights=top[same]**6).clip(0,1)
        output.append(dict(label=CLASSES[ids[first]],score=float(top[first]),box=coords.tolist()))
        ordered = ordered[~related]
    return output


class PatchModel:
    def __init__(self,path,device="cpu"):
        if sha(path) != PATCH_SHA:
            raise ValueError("S07 regional checkpoint mismatch")
        import torch
        payload = torch.load(path,map_location="cpu",weights_only=True)
        if payload["backbone"]!=DINO_SHA or tuple(payload["names"])!=CLASSES:
            raise ValueError("S07 regional class mismatch")
        self.net = visual(path.parent/"dino",device)
        self.weight = payload["weight"].to(device)
        self.bias = payload["bias"].to(device)
        self.threshold = payload["threshold"]
        self.boxes = grid()

    def predict(self,frames):
        import numpy as np
        import torch
        with torch.inference_mode():
            f = windows(encode(self.net,frames),np.stack([self.boxes]*len(frames)))
            pred = (f@self.weight.T+self.bias).softmax(1).cpu().numpy()
            return [decode(s,self.boxes,self.threshold) for s in np.split(pred,len(frames))]
