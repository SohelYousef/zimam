"""Train independent two-channel material masks from box interiors, weighting small plumes."""
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from zimam_v2.sadeem_s09 import mask_head,CLASSES,HEIGHT as H,WIDTH as W,components
from zimam_v2.sadeem_s08 import FUSION_SHA
from zimam_v2.sadeem_materials import S07_SHA
from zimam_v2.sadeem_patches import DINO_SHA
from zimam_v2.sadeem_compare import read,write,sha,match
from zimam_v2.sadeem_s09 import MASK_SHA,load_head
p=Path('.local/sadeem/S10');cache=p.parent/'S09/learn';out=p/'selected'
parent=load_head(out/'masks.pt',MASK_SHA)
base=read(cache/'data.json')
rows=base+read(p/'train/labels.json')
assert {r['source'] for r in rows if r['split']=='valid'}.isdisjoint({r['source'] for r in rows if r['split']=='train'})
assert len(rows)==761
torch.manual_seed(210);torch.set_num_threads(2)
train=[i for i,r in enumerate(rows) if r['split']=='train']
valid=[i for i,r in enumerate(rows) if r['split']=='valid']
x=torch.empty((len(rows),768,H,W),device='cuda',dtype=torch.float16)
for i in range(0,len(base),8):x[i:i+8]=torch.from_numpy(np.load(cache/f'{i:04d}.npy'))
x[len(base):]=torch.from_numpy(np.load(p/'train/new.npy'))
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
ids=torch.tensor(train+list(range(len(base),len(rows)))*2,device='cuda')
net=mask_head().cuda()
net.load_state_dict(parent['state'][0])
opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.025)
posw=torch.tensor([3.,5.],device='cuda')[None,:,None,None]
history=[];best=[-10,-10];selection=[None,None];params=[None,None]
for epoch in range(1,25):
 net.train();opt.param_groups[0]['lr']=.0007*(1-.78*epoch/24)
 for ix in ids[torch.randperm(len(ids),device='cuda')].split(16):
  features=F.dropout2d(x[ix].float(),.16)*10
  z=net(features)
  loss=F.binary_cross_entropy_with_logits(z,t[ix],weight=weights[ix],pos_weight=posw)
  opt.zero_grad();loss.backward();opt.step()
 if epoch%2:continue
 net.eval()
 with torch.inference_mode():probs=net(x[valid].float()*10).sigmoid().cpu().numpy()
 for cut in [.25,.35,.45,.55,.65,.75,.85,.9,.95]:
  ds=[components(z,[cut,cut],minimum=6) for z in probs]
  for c in (0,1):
   tp=fp=fn=bg=0
   for i,d in zip(valid,ds,strict=True):
    refs=[b for j,*b in rows[i]['labels'] if j==2*c]
    pred=[dict(box=a.box,score=a.score) for a in d if a.label==CLASSES[c]]
    v=match(refs,pred)
    tp+=v['tp'];fp+=v['fp'];fn+=v['fn'];bg+=int(not refs and len(pred)>0)
   f=2*tp/max(1,2*tp+fp+fn)
   rank=f-.012*bg-.002*fp
   if c==0:history.append(dict(epoch=epoch,cut=cut,f1=f,rank=rank,tp=tp,fp=fp,fn=fn,bg=bg))
   if rank>best[c]:
    best[c]=rank
    selection[c]=dict(threshold=cut,tp=tp,fp=fp,fn=fn,background=bg,f1=f,epoch=epoch)
    params[c]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
 print(epoch,[(s['tp'],s['fp'],s['threshold']) for s in selection],flush=True)
file=out/'mist.pt'
with file.open('xb') as f:torch.save(dict(state=params[0],threshold=selection[0]['threshold'],parent=MASK_SHA,backbone=DINO_SHA),f)
doc=dict(metrics=selection[0],sha256=sha(file),parent=MASK_SHA,index=sha(cache/'data.json'),new=sha(p/'train/labels.json'),train=len(train),valid=len(valid),epochs=24,history=history)
write(p/'train/fit.json',doc)
print(doc['metrics'],sha(file))
