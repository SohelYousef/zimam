"""Fit a center/size detector on frozen S08 representations; choose per-class thresholds on validation only."""
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from zimam_v2.sadeem_s09 import make_head,CLASSES,HEIGHT as H,WIDTH as W,decode
from zimam_v2.sadeem_s08 import FUSION_SHA
from zimam_v2.sadeem_materials import S07_SHA
from zimam_v2.sadeem_patches import DINO_SHA
from zimam_v2.sadeem_compare import read,write,sha,match
p=Path('.local/sadeem/S09')
cache=p/'learn'
rows=read(cache/'data.json')
torch.manual_seed(109)
torch.set_num_threads(2)
out=p/'head';out.mkdir(exist_ok=True)
def targets(rows):
 y,x=np.mgrid[:H,:W]+.5
 t=np.zeros((len(rows),2,6,H,W),np.float32)
 for j,r in enumerate(rows):
  for c,x1,y1,x2,y2 in r['labels']:
   if c not in (0,2):continue
   z=t[j,c//2]
   w,h=(x2-x1)*W,(y2-y1)*H
   cx,cy=(x1+x2)*W/2,(y1+y2)*H/2
   dx,dy=cx-x,cy-y
   heat=np.exp(-.5*((dx/np.clip(w*.13,.65,2.0))**2+(dy/np.clip(h*.13,.65,2.0))**2))
   heat[np.unravel_index(heat.argmax(),heat.shape)]=1
   best=heat>z[0]
   z[0]=np.maximum(z[0],heat)
   for target,value in zip(z[1:],(dx,dy,np.log(max(.2,w)),np.log(max(.2,h)),1.45 if w*h<12 else 1.)):
    target[best]=np.broadcast_to(value,x.shape)[best]
 return torch.tensor(t,device='cuda')
train=[i for i,r in enumerate(rows) if r['split']=='train']
valid=[i for i,r in enumerate(rows) if r['split']=='valid']
print(len(train),len(valid),flush=True)
x=torch.empty((len(rows),768,H,W),device='cuda',dtype=torch.float16)
for i in range(0,len(rows),8):x[i:i+8]=torch.from_numpy(np.load(cache/f'{i:04d}.npy'))
tr=torch.tensor(train,device='cuda')
target=targets(rows)
net=make_head().cuda()
with torch.no_grad():net[-1].bias[[0,5]]=-3.4
opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
def measure(dets,c,threshold):
 tp=fp=fn=bg=0
 for i,det in zip(valid,dets,strict=True):
  refs=[box for t,*box in rows[i]['labels'] if t==c*2]
  pred=[dict(box=d.box,score=d.score) for d in det if d.label==CLASSES[c] and d.score>=threshold]
  a=match(refs,pred)
  tp+=a['tp'];fp+=a['fp'];fn+=a['fn'];bg+=int(not refs and bool(pred))
 return dict(threshold=threshold,tp=tp,fp=fp,fn=fn,background=bg,f1=2*tp/max(1,2*tp+fp+fn))
best=-1
for epoch in range(1,81):
 net.train()
 opt.param_groups[0]['lr']=.0015*min(1,epoch/4)*(.15+.85*np.cos(epoch*np.pi/160)**2)
 losses=[]
 for ids in tr[torch.randperm(len(tr),device='cuda')].split(20):
  z=x[ids].float();t=target[ids]
  if torch.rand(())<.5:
   z=z.flip(-1);t=t.flip(-1);t[:,:,1]*=-1
  z=F.dropout2d(z,.11,training=True)
  pred=net(z).reshape(len(ids),2,5,H,W)
  s=pred[:,:,0].sigmoid().clamp(1.e-6,1-1.e-6)
  heat=t[:,:,0];loc=heat.eq(1)
  weight=t[:,:,5]
  pos=-(1-s)**2*torch.log(s)*loc*weight
  neg=-s**2*torch.log1p(-s)*(1-heat)**4*(~loc)
  reg=F.smooth_l1_loss(pred[:,:,1:5],t[:,:,1:5],reduction='none',beta=.28).sum(2)
  loss=(pos.sum()+.30*neg.sum()+.85*(reg*weight*heat.pow(3)).sum())/loc.sum().clamp(min=6)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
  losses.append(loss.detach())
 if epoch%5:continue
 net.eval()
 with torch.inference_mode():
  val=net(x[valid].float())
  ds=decode(val,[.1,.1])
 metrics=[[measure(ds,c,t) for t in (.1,.15,.20,.25,.30,.35,.4,.45,.5,.55,.60,.65,.70,.75,.8,.85)] for c in range(2)]
 def rank(row):return row['f1']-.014*row['background']-.002*row['fp']
 chosen=[max(group,key=lambda t:(rank(t),t['threshold'])) for group in metrics]
 score=sum(rank(v) for v in chosen)
 print(epoch,round(torch.stack(losses).mean().item(),3),[(r['threshold'],r['tp'],r['fp'],r['background']) for r in chosen],round(score,3),flush=True)
 if score>best:
  best=score
  select=dict(metrics=chosen,epoch=epoch,thresholds=[v['threshold'] for v in chosen],train=len(train),valid=len(valid),index=sha(cache/'data.json'))
  params={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
file=out/'plumes.pt'
with file.open('xb') as f:torch.save(dict(state=params,classes=CLASSES,thresholds=select['thresholds'],detector=S07_SHA,fusion=FUSION_SHA,backbone=DINO_SHA),f)
write(out/'summary.json',dict(**select,sha256=sha(file)))
print(select,sha(file))
