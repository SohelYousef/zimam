"""Train two local classifiers on verified S07/S09 material boxes and fresh drone clips."""
import json, hashlib, csv, os
from pathlib import Path
import cv2,numpy as np,torch
from zimam_v2.sadeem_s13 import hot_regions,pooled,hot_vector
from zimam_v2.sadeem_s09 import features
from zimam_v2.sadeem_patches import visual,encode
from zimam_v2.core import iou
p=Path('.local/sadeem/S13')
cache=p.parent/'S09/learn'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
torch.set_num_threads(2);torch.manual_seed(1313);cv2.setNumThreads(2)
rows=json.loads((cache/'data.json').read_text())
tasks={'fire':[],'fog':[]}
def append(k,r,v,y,box):
 tasks[k].append((r['split'],r['source'],v,int(y),box))
def sample(r,frame,g):
 for c,*box in r['labels']:
  if c in [0,1]: append('fog',r,pooled(g,box),c,box)
 for box,color in hot_regions(frame):
  x,y,a,b=box;cx=(x+a)/2;cy=(y+b)/2
  fire=any(c==4 and (l<=cx<=h and t<=cy<=v or iou(box,(l,t,h,v))>.20) for c,l,t,h,v in r['labels'])
  if r['source']=='front' and not fire:continue
  if r['source'] in ('slope','ridge'):continue
  append('fire',r,hot_vector(g,box,color),fire,box)
for i in range(0,len(rows),8):
 grids=np.load(cache/f'{i:04d}.npy')
 for r,g in zip(rows[i:i+8],grids,strict=True):
  assert sha(r['path'])==r['sha256']
  sample(r,cv2.imread(r['path']),g)
print('Prior',[(k,len(v))for k,v in tasks.items()],flush=True)
net=visual(p.parent/'S12/selected/dino','cuda')
fresh=[]
for k in ('front','burn','slope','ridge'):
 path=p/f'{k}.mp4'
 assert sha(path)==json.load(open(path.with_suffix('.json')))['video_sha']
 cap=cv2.VideoCapture(str(path))
 for i in range(int(cap.get(7))):
  ok,im=cap.read();assert ok
  if i%4:continue
  if k=='front':
   y=.23+.0066*i
   labels=[[4,.63,y,.89,min(1.,y+.50)],[0,.54,max(.01,y-.29),.98,min(.98,y+.23)]]
  elif k=='ridge':labels=[[0,.22,.28,.59,.97],[0,.78,.0,1.,.51]]
  elif k=='slope':labels=[[0,.10,.08,.56,.67]]
  else:labels=[]
  fresh.append((dict(source=k,frame=i,split='train',labels=labels),im))
 cap.release()
with torch.inference_mode():
 for i in range(0,len(fresh),6):
  batch=fresh[i:i+6]
  z=features(encode(net,[im for r,im in batch])).cpu().numpy()
  for (r,im),g in zip(batch,z,strict=True):sample(r,im,g)
out={};hist={}
for k,ss in tasks.items():
 data=np.stack([r[2] for r in ss]);y=np.array([r[3]for r in ss],np.float32)
 train=np.array([r[0]=='train' for r in ss]);valid=~train
 print(k,data.shape,'train',train.sum(),y[train].sum(),'valid',valid.sum(),y[valid].sum(),flush=True)
 mu=data[train].mean(0)
 scale=np.ones(data.shape[1],dtype=np.float32)
 if k=='fire':
  scale[:768]=.70
  scale[768:]=.14/np.maximum(data[train,768:].std(0),.08)
 x=torch.tensor((data-mu)*scale)
 truth=torch.tensor(y)
 model=torch.nn.Linear(x.size(1),1)
 opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.025)
 counts=np.bincount(y[train].astype(int))
 weights=torch.tensor([train.sum()/(2*counts[int(v)])for v in y],dtype=torch.float32)
 for epoch in range(200):
  logits=model(x).flatten()
  loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[train],truth[train],weight=weights[train])
  opt.zero_grad();loss.backward();opt.step()
 out[k+'mean']=mu;out[k+'scale']=scale
 out[k+'coef']=model.weight.detach().flatten().numpy()
 out[k+'bias']=model.bias.detach().numpy()[0]
 scores=torch.sigmoid(model(x)).detach().numpy().flatten()
 hist[k]=dict(epochs=200,train=int(train.sum()),positive=int(y[train].sum()),valid=int(valid.sum()),valid_pos=int(y[valid].sum()),loss=float(loss.detach()),scores={})
 for cut in (.5,.7,.8,.9,.95,.98):
  pred=(scores>=cut)&valid
  hist[k]['scores'][cut]=[int(y[pred].sum()),int(pred.sum()-y[pred].sum())]
 print(k,hist[k])
 with (p/(k+'-samples.csv')).open('w',newline='') as f:
  wr=csv.writer(f);wr.writerow(['split','source','reference','score','box'])
  for (spl,src,v,y0,b),s in zip(ss,scores): wr.writerow([spl,src,y0,round(float(s),6),b])
np.savez(p/'regions.npz',**out)
meta=dict(sha=sha(p/'regions.npz'),prior=sha(cache/'data.json'),tasks=hist,new=[r for r,im in fresh])
(p/'fit.json').write_text(json.dumps(meta,indent=2))
print('New frames',len(fresh),meta['sha'])
