"""Calibrate a second opinion using S10's original training split only."""
import numpy as np
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from zimam_v2.sadeem_s11 import pooled, MIST_SHA, CONTEXT_SHA
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S11');old=p.parent/'S10';learn=p.parent/'S09/learn'
base=read(learn/'data.json')
rows=base+read(old/'train/labels.json')
extra=np.load(old/'train/new.npy',mmap_mode='r')
X=[];labels=[];train=[];weights=[]
rng=np.random.default_rng(411)
def overlap(b,c):
 l,t,r,z=b;u,v,h,w=c
 return max(0,min(h,r)-max(l,u))*max(0,min(w,z)-max(t,v))/((r-l)*(z-t))
for i,row in enumerate(rows):
 if i<len(base):
  if i%8==0:batch=np.load(learn/f'{i:04d}.npy',mmap_mode='r')
  data=batch[i%8]
 else:data=extra[i-len(base)]
 smoke=[b for c,*b in row['labels'] if c==0]
 samples=[(b,1,1.) for b in smoke]+[(b,0,1.) for c,*b in row['labels'] if c in [1,2,3,5] and all(overlap(b,s)<.2 for s in smoke)]
 if not smoke:samples.append(([0,0,1,1],0,.55))
 for _ in range(3):
  l,t=rng.uniform(0,.82,2);r,b=np.minimum(1,np.array([l,t])+rng.uniform(.12,.48,2))
  box=[l,t,r,b]
  if all(overlap(box,s)<.02 for s in smoke):samples.append((box,0,.24))
 feats=pooled(data.astype(np.float32),[t[0] for t in samples])
 X.extend(feats)
 for box,y,w in samples:
  labels.append(y);weights.append(w);train.append(row['split']=='train')
X=np.asarray(X,dtype=np.float64);labels=np.array(labels);train=np.array(train)
x=X[train];y=labels[train];w=np.array(weights)[train]
w[y==1]*=w[y==0].sum()/w[y==1].sum()
def loss(v):
 a=x@v[:-1]+v[-1];delta=w*(expit(a)-y)
 reg=.14
 return w@(np.logaddexp(0,a)-y*a)+reg*.5*(v[:-1]@v[:-1]),np.r_[x.T@delta+reg*v[:-1],delta.sum()]
res=minimize(loss,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=200))
assert res.success,res.message
coef=res.x.astype('float32')
s=expit(X[~train]@coef[:-1]+coef[-1]);y=labels[~train]
records=[]
for cut in np.arange(.1,.86,.05):
 tp=int(sum((s>=cut)&(y==1)));fp=int(sum((s>=cut)&(y==0)))
 records.append(dict(cut=round(float(cut),2),tp=tp,fp=fp,fn=int(sum(y)-tp),f1=2*tp/(sum(y)+tp+fp)))
best=max([v for v in records if v['tp']>=.9*sum(y)] or records,key=lambda v:v['f1'])
out=p/'selected/quality.npz'
with out.open('xb') as f:np.savez(f,coef=coef,cut=best['cut'],mist=MIST_SHA,context=CONTEXT_SHA)
a=dict(train=int(train.sum()),positive=int(labels[train].sum()),valid=int(sum(~train)),images=sum(r['split']=='train'for r in rows),iterations=res.nit,sha256=sha(out),best=best,base=sha(learn/'data.json'),extra=sha(old/'train/labels.json'))
print(a);write(p/'quality.json',dict(**a,history=records))
