from pathlib import Path
import csv,cv2,numpy as np,torch
from torchvision.ops import box_iou
from zimam_v2.sadeem_regions import proposals,extract,classify
from zimam_v2.sadeem_scene import mobile,MOBILE_SHA
from zimam_v2.sadeem_materials import NAMES
from zimam_v2.sadeem_compare import read,write,sha,reference,match
from zimam_v2.sadeem_s06 import verify

p=Path('.local/sadeem/S06')
root=p/'data'; digest=verify(root)
out=p/'regions'
out.mkdir(exist_ok=False)
cv2.setNumThreads(1);torch.manual_seed(41);torch.set_num_threads(3)
file=p.parent/'S05/research/mobilenet_v3_large-5c1a4163.pth'
assert sha(file)==MOBILE_SHA
visual=torch.load(file,map_location='cpu',weights_only=True)
net=mobile(visual,'cuda:0')
rng=np.random.default_rng(41)
grid=proposals()
allrows=list(csv.DictReader((root/'manifest.csv').open()))
bg=len(NAMES)
def image(r,flip=False):
 f=root/r['split']/'images'/(r['name']+'.jpg')
 im=cv2.imread(str(f)); lab=f.parent.parent/'labels'/(f.stem+'.txt')
 refs=np.array(reference(lab),dtype='float32').reshape(-1,4)
 cls=np.array([int(l.split()[0]) for l in lab.read_text().splitlines()],int)
 # Narrow plumes remain the task of the main detector.
 if flip:
  im=cv2.flip(im,1)
  refs[:,[0,2]]=1-refs[:,[2,0]]
  if rng.uniform()<.65:
   a=rng.uniform(.58,.94)
   im=cv2.convertScaleAbs(im,alpha=a,beta=(1-a)*rng.uniform(105,231))
 return im,refs,cls
def tiles(ref,cls):
 n=36;neg=grid
 if len(ref):
  ov=box_iou(torch.tensor(grid),torch.tensor(ref))
  v,i=ov.max(1)
  good=((ref[:,2:]-ref[:,:2]).prod(1)>.009)
  pos=np.concatenate([ref[good],grid[v.numpy()>.55]])
  labels=np.concatenate([cls[good],cls[i.numpy()[v.numpy()>.55]]])
  neg=grid[v.numpy()<.17]
  if not len(neg):neg=grid[v.argsort()[:8].numpy()]
  if len(pos):
   count=16
   choice=rng.integers(len(pos),size=count)
   return np.vstack([pos[choice],neg[rng.integers(len(neg),size=n-count)]]),np.r_[labels[choice],np.full(n-count,bg)]
 return neg[rng.integers(len(neg),size=n)],np.full(n,bg)
train=[r for r in allrows if r['split']=='train']
xs=[];ys=[]
for flip in [False,True]:
 for i in range(0,len(train),10):
  batch=[image(r,flip) for r in train[i:i+10]]
  rect,labels=zip(*(tiles(b,c) for _,b,c in batch))
  xs.append(extract(net,[im for im,_,_ in batch],np.stack(rect)).cpu())
  ys.append(np.concatenate(labels))
 print('features',flip,flush=True)
x=torch.cat(xs).to('cuda:0')
y=torch.tensor(np.concatenate(ys),device=x.device).long()
freq=y.bincount(minlength=bg+1)
print('labels',freq.tolist(),flush=True)
weight=(freq.float().max()/freq.clamp(min=1)).pow(.66)
weight[bg]*=1.55
model=torch.nn.Linear(x.shape[1],bg+1).to(x.device)
opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.02)
for epoch in range(25):
 opt.param_groups[0]['lr']=.025*(1-.90*epoch/24)
 for ind in torch.randperm(len(x),device=x.device).split(768):
  opt.zero_grad()
  loss=torch.nn.functional.cross_entropy(model(x[ind]),y[ind],weight=weight)
  loss.backward()
  opt.step()
model.eval()
val=[image(r) for r in allrows if r['split']=='valid']
pred=[]
with torch.no_grad():
 for i in range(0,len(val),5):
  batch=val[i:i+5]
  f=extract(net,[im for im,_,_ in batch],np.stack([grid]*len(batch)))
  pred.extend(model(f).softmax(1).cpu().chunk(len(batch)))
def assess(thr):
 tp=fp=fn=0
 for scores,(_,refs,cls) in zip(pred,val,strict=True):
  outputs=classify(scores,grid,thr)
  for c,name in enumerate(NAMES):
   m=match(refs[cls==c].tolist(),[d for d in outputs if d['label']==name])
   tp+=m['tp'];fp+=m['fp'];fn+=m['fn']
 return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn))
metrics={t:assess(t) for t in [.40,.55,.70,.85]}
threshold=max(metrics,key=lambda t:(metrics[t]['f1'],t))
print('validation',metrics,threshold,flush=True)
f=out/'boxes.pt'
torch.save(dict(names=NAMES,backbone=MOBILE_SHA,visual=visual,weight=model.weight.detach().cpu(),bias=model.bias.detach().cpu(),threshold=threshold),f)
write(out/'selection.json',dict(sha256=sha(f),manifest=digest,metrics=metrics,threshold=threshold))
print(sha(f))
