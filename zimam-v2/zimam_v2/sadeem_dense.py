"""Independent material maps derived from boxed regions, for human inspection."""
from .sadeem_patches import DINO_SHA, CLASSES, visual, encode
from .sadeem_data import sha

DENSE_SHA = "63c4cc2b1f4275011b7c3f51a25b5d9fd1ef35aa6af114d0254585f1e79d5ccf"


def vectors(levels):
    import torch
    import torch.nn.functional as F
    x = levels[0]
    n,_,h,w = x.shape
    y,u = torch.meshgrid((torch.arange(h,device=x.device)+.5)/h,
                         (torch.arange(w,device=x.device)+.5)/w,indexing="ij")
    features = [F.normalize(v,dim=1) for v in levels]
    features.append(torch.stack((u*.12,y*.48,(1-y)**2*.36),0)[None].expand(n,-1,-1,-1))
    return torch.cat(features,dim=1).permute(0,2,3,1)


def regions(prob, threshold):
    """Separate connected components in each class map, even when they overlap."""
    import numpy as np
    import cv2
    h,w,_ = prob.shape
    out = []
    for c,label in enumerate(CLASSES):
        z=prob[:,:,c]
        mask=(z>=threshold).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,group,stats,_=cv2.connectedComponentsWithStats(mask,8)
        for i in range(1,count):
            x,y,bw,bh,area=map(int,stats[i])
            if area < (2 if label=="flame" else 8):
                continue
            score=float(z[(group==i)&(z>=threshold)].mean()) if (z[group==i]>=threshold).any() else 0
            if score < threshold:
                continue
            out.append(dict(label=label,score=score,box=[x/w,y/h,(x+bw)/w,(y+bh)/h]))
    return sorted(out,key=lambda d:d['score'],reverse=True)


class DenseModel:
    def __init__(self,path,device="cpu"):
        if sha(path) != DENSE_SHA:
            raise ValueError("S07 map checkpoint mismatch")
        import torch
        data=torch.load(path,map_location="cpu",weights_only=True)
        if data["backbone"]!=DINO_SHA or tuple(data["names"])!=CLASSES:
            raise ValueError("S07 map class mismatch")
        self.net=visual(path.parent/"dino",device)
        self.threshold=data["threshold"]
        self.weight=data["weight"].to(device)
        self.bias=data["bias"].to(device)

    def predict(self,frames):
        import torch
        with torch.inference_mode():
            x=vectors(encode(self.net,frames))
            z=(x@self.weight.T+self.bias).sigmoid().cpu().numpy()
            return [regions(a,self.threshold) for a in z]
