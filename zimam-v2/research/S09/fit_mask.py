"""Train independent two-channel material masks from box interiors, weighting small plumes."""
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from zimam_v2.sadeem_s09 import mask_head,CLASSES,HEIGHT as H,WIDTH as W,components
from zimam_v2.sadeem_s08 import FUSION_SHA
from zimam_v2.sadeem_materials import S07_SHA
from zimam_v2.sadeem_patches import DINO_SHA
from zimam_v2.sadeem_compare import read,write,sha,match
p=Path('.local/sadeem/S09');cache=p/'learn';out=p/'head'
rows=read(cache/'data.json')
torch.manual_seed(209);torch.set_num_threads(2)
train=[i for i,r in enumerate(rows) if r['split']=='train']
valid=[i for i,r in enumerate(rows) if r['split']=='valid']
x=torch.empty((len(rows),768,H,W),device='cuda',dtype=torch.float16)
for i in range(0,len(rows),8):x[i:i+8]=torch.from_numpy(np.load(cache/f'{i:04d}.npy'))
y,xg=np.mgrid[:H,:W]+.5
labels=np.zeros((len(rows),2,H,W),np.float32)
weights=np.ones_like(labels)
for j,r in enumerate(rows):
 for c,l,t,u,b in r['labels']:
  if c not in [0,2]: continue
  c=c//2; w=(u-l)*W;h=(b-t)*H
  delta=np.maximum(abs((xg-(l+u)*.5*W)/max(.65,w/2)),abs((y-(t+b)*.5*H)/max(.65,h/2)))
  mask=delta<=1.
  labels[j,c,mask]=1
  weights[j,c,mask]=np.clip(np.sqrt(38/(w*h)),1,3.5)*np.clip((1.15-delta[mask])*2.3,.35,1.)
t=torch.tensor(labels,device='cuda')
weights=torch.tensor(weights,device='cuda')
ids=torch.tensor(train,device='cuda')
net=mask_head().cuda()
opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
posw=torch.tensor([3.,5.],device='cuda')[None,:,None,None]
best=[-10,-10];selection=[None,None];params=[None,None]
for epoch in range(1,31):
 net.train();opt.param_groups[0]['lr']=.003*(1-.78*epoch/30)
 for ix in ids[torch.randperm(len(ids),device='cuda')].split(16):
  features=F.dropout2d(x[ix].float(),.16)*10
  z=net(features)
  loss=F.binary_cross_entropy_with_logits(z,t[ix],weight=weights[ix],pos_weight=posw)
  opt.zero_grad();loss.backward();opt.step()
 if epoch%3:continue
 net.eval()
 with torch.inference_mode():probs=net(x[valid].float()*10).sigmoid().cpu().numpy()
 for cut in [.25,.35,.45,.55,.65,.75,.85,.9,.95]:
  ds=[components(z,[cut,cut]) for z in probs]
  for c in (0,1):
   tp=fp=fn=bg=0
   for i,d in zip(valid,ds,strict=True):
    refs=[b for j,*b in rows[i]['labels'] if j==2*c]
    pred=[dict(box=a.box,score=a.score) for a in d if a.label==CLASSES[c]]
    v=match(refs,pred)
    tp+=v['tp'];fp+=v['fp'];fn+=v['fn'];bg+=int(not refs and len(pred)>0)
   f=2*tp/max(1,2*tp+fp+fn)
   rank=f-.004*bg-.0007*fp
   if rank>best[c]:
    best[c]=rank
    selection[c]=dict(threshold=cut,tp=tp,fp=fp,fn=fn,background=bg,f1=f,epoch=epoch)
    params[c]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 print(epoch,[(s['tp'],s['fp'],s['threshold']) for s in selection],flush=True)
file=out/'masks.pt'
with file.open('xb') as f:torch.save(dict(state=params,classes=CLASSES,thresholds=[r['threshold'] for r in selection],detector=S07_SHA,fusion=FUSION_SHA,backbone=DINO_SHA),f)
doc=dict(metrics=selection,sha256=sha(file),index=sha(cache/'data.json'),train=len(train),valid=len(valid))
write(out/'masks.json',doc)
print(doc)
