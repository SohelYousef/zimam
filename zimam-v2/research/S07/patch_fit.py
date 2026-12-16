"""Fit independent proposal scores and select a single threshold on validation."""
import csv,cv2,torch,numpy as np,shutil
from pathlib import Path
from torchvision.ops import box_iou
from zimam_v2.sadeem_patches import CLASSES,visual,encode,windows,grid,DINO_SHA,decode
from zimam_v2.sadeem_s07 import verify,protect
from zimam_v2.sadeem_compare import write,sha,match,reference
p=Path('.local/sadeem/S07')
root=p/'data'
protect(p);manifest=verify(root)
torch.set_num_threads(3);cv2.setNumThreads(1);torch.manual_seed(47)
rng=np.random.default_rng(47)
rows=list(csv.DictReader((root/'manifest.csv').open()))
boxes=grid();bg=len(CLASSES)
net=visual(p/'research/dino','cuda:0')
def load(r,flip):
 f=root/r['split']/'images'/(r['name']+'.jpg')
 im=cv2.imread(str(f))
 lab=f.parent.parent/'labels'/(f.stem+'.txt')
 ref=np.asarray(reference(lab),dtype='float32').reshape(-1,4)
 cls=np.array([int(l.split()[0]) for l in lab.read_text().splitlines()],int)
 if flip:
  im=cv2.flip(im,1);ref[:,[0,2]]=1-ref[:,[2,0]]
  a=rng.uniform(.56,1)
  im=cv2.convertScaleAbs(im,alpha=a,beta=(1-a)*rng.uniform(105,225))
 return im,ref,cls
def sample(ref,cls):
 n=48
 if not len(ref):return boxes[rng.integers(len(boxes),size=n)],np.full(n,bg)
 scores=box_iou(torch.tensor(boxes),torch.tensor(ref))
 overlaps,i=scores.max(1);v=overlaps.numpy()
 good=np.prod(ref[:,2:]-ref[:,:2],axis=1)>=.0025
 pos=np.concatenate([ref[good],boxes[v>=.53]])
 ids=np.concatenate([cls[good],cls[i.numpy()[v>=.53]]])
 valid=np.flatnonzero(v<.16)
 if not len(valid):valid=np.argsort(v)[:8]
 choice=rng.choice(valid,n,replace=True)
 labels=np.full(n,bg);items=boxes[choice].copy()
 if len(pos):
  nn=18; pick=rng.choice(len(pos),nn)
  items[:nn]=pos[pick];labels[:nn]=ids[pick]
  # Exact references of each visible material share the batch with sliding windows.
  k=min(8,int(good.sum()))
  items[:k]=ref[good][:k];labels[:k]=cls[good][:k]
 return items,labels
train=[r for r in rows if r['split']=='train']
valid=[r for r in rows if r['split']=='valid']
x=[];y=[]
for flip in [False,True]:
 for j in range(0,len(train),5):
  batch=[load(r,flip) for r in train[j:j+5]]
  regions,labels=zip(*(sample(ref,cls) for _,ref,cls in batch))
  x.append(windows(encode(net,[im for im,_,_ in batch]),np.stack(regions)).cpu())
  y.append(np.concatenate(labels))
 print('Encoded',len(train),flip,flush=True)
x=torch.cat(x).cuda();y=torch.as_tensor(np.concatenate(y),device=x.device).long()
hist=y.bincount(minlength=bg+1)
print('sampled',hist.tolist(),flush=True)
head=torch.nn.Linear(x.shape[1],bg+1).to(x.device)
weights=(hist.max()/hist.clamp(min=1)).pow(.45);weights[bg]*=1.65
opt=torch.optim.AdamW(head.parameters(),lr=.026,weight_decay=.016)
for ep in range(26):
 opt.param_groups[0]['lr']=.026*(1-.88*ep/25)
 for ids in torch.randperm(len(x),device=x.device).split(768):
  opt.zero_grad()
  loss=torch.nn.functional.cross_entropy(head(torch.nn.functional.dropout(x[ids],.13)),y[ids],weight=weights)
  loss.backward();opt.step()
head.eval()
pred=[]
with torch.inference_mode():
 for j in range(0,len(valid),5):
  batch=[load(r,False) for r in valid[j:j+5]]
  z=windows(encode(net,[im for im,_,_ in batch]),np.stack([boxes]*len(batch)))
  scores=np.split(head(z).softmax(1).cpu().numpy(),len(batch))
  pred.extend((s,b,c) for s,(_,b,c) in zip(scores,batch))
def stats(t):
 tp=fp=fn=wrong=0
 for scores,ref,classes in pred:
  outputs=decode(scores,boxes,t)
  if 0 not in classes and any(d['label']=='smoke' for d in outputs):wrong+=1
  for j,k in enumerate(CLASSES):
   a=match(ref[classes==j].tolist(),[d for d in outputs if d['label']==k])
   tp+=a['tp'];fp+=a['fp'];fn+=a['fn']
 return dict(tp=tp,fp=fp,fn=fn,wrong_smoke=wrong,f1=2*tp/(2*tp+fp+fn))
metrics={t:stats(t) for t in [.45,.55,.65,.75,.85,.93]}
thr=max(metrics,key=lambda t:(metrics[t]['f1']-.01*metrics[t]['wrong_smoke'],t))
print(metrics,thr,flush=True)
dst=p/'regions'
dst.mkdir()
shutil.copytree(p/'research/dino',dst/'dino')
f=dst/'boxes.pt'
torch.save(dict(names=CLASSES,weight=head.weight.detach().cpu(),bias=head.bias.detach().cpu(),threshold=thr,backbone=DINO_SHA),f)
write(dst/'selection.json',dict(sha256=sha(f),manifest=manifest,threshold=thr,metrics=metrics))
print(sha(f))
