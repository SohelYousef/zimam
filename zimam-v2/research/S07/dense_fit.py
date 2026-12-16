from zimam_v2.sadeem_dense import regions,vectors,visual,encode,CLASSES,DINO_SHA
from zimam_v2.sadeem_s07 import protect,verify
from zimam_v2.sadeem_compare import sha,write,match,reference
from pathlib import Path
import numpy as np,torch,cv2,csv
p=Path('.local/sadeem/S07')
protect(p);root=p/'data';digest=verify(root)
rng=np.random.default_rng(107);torch.manual_seed(107)
torch.set_num_threads(2);cv2.setNumThreads(1)
out=p/'regions'
net=visual(out/'dino','cuda:0')
rows=list(csv.DictReader((root/'manifest.csv').open()))
train=[r for r in rows if r['split']=='train']
valid=[r for r in rows if r['split']=='valid']
def load(r):
 f=root/r['split']/'images'/(r['name']+'.jpg');l=f.parent.parent/'labels'/(f.stem+'.txt')
 ref=[(int(t.split()[0]),b) for t,b in zip(l.read_text().splitlines(),reference(l),strict=True)]
 return cv2.imread(str(f)),ref
def encode_rows(records):
 for j in range(0,len(records),6):
  batch=[load(r) for r in records[j:j+6]]
  xs=vectors(encode(net,[im for im,_ in batch])).cpu()
  for f,(_,refs) in zip(xs,batch,strict=True):yield f,refs
xx=[];yy=[]
Y,X=np.mgrid[:22,:36];Y=(Y+.5)/22;X=(X+.5)/36
for f,refs in encode_rows(train):
 labels=np.zeros((22,36,6),dtype='float32')
 for c,(x,y,r,b) in refs:
  labels[(X>x)&(X<r)&(Y>y)&(Y<b),c]=1
 select=rng.choice(22*36,size=230,replace=False)
 xx.append(f.flatten(0,1)[select])
 yy.append(labels.reshape(-1,6)[select])
x=torch.cat(xx).cuda()
y=torch.tensor(np.concatenate(yy),device=x.device)
print(x.shape,y.sum(0).tolist(),flush=True)
pos=((len(y)-y.sum(0))/y.sum(0).clamp(min=1)).sqrt().clamp(max=13)
model=torch.nn.Linear(x.shape[1],6).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=.028,weight_decay=.006)
for epoch in range(30):
 opt.param_groups[0]['lr']=.028*(1-.9*epoch/29)
 for idx in torch.randperm(len(x),device=x.device).split(2048):
  logits=model(torch.nn.functional.dropout(x[idx],.1))
  loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y[idx],pos_weight=pos)
  opt.zero_grad();loss.backward();opt.step()
model.eval()
with torch.no_grad():
 val=[(model(f.cuda()).sigmoid().cpu().numpy(),r) for f,r in encode_rows(valid)]
def check(t):
 tp=fp=fn=wrong=0
 for z,refs in val:
  ds=regions(z,t)
  if not any(c==0 for c,b in refs) and any(a['label']=='smoke' for a in ds):wrong+=1
  for c,k in enumerate(CLASSES):
   a=match([b for i,b in refs if i==c],[d for d in ds if d['label']==k])
   tp+=a['tp'];fp+=a['fp'];fn+=a['fn']
 return dict(tp=tp,fp=fp,fn=fn,wrong_smoke=wrong,f1=2*tp/(2*tp+fp+fn))
metrics={t:check(t) for t in [.35,.45,.55,.65,.75,.85,.93]}
thr=max(metrics,key=lambda t:(metrics[t]['f1']-.01*metrics[t]['wrong_smoke'],t))
print(metrics,thr)
path=out/'dense.pt'
with path.open('xb') as target:torch.save(dict(names=CLASSES,weight=model.weight.detach().cpu(),bias=model.bias.detach().cpu(),threshold=thr,backbone=DINO_SHA),target)
write(out/'dense.json',dict(sha256=sha(path),manifest=digest,threshold=thr,metrics=metrics))
print(sha(path))
