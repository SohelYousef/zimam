"""Fit source-balanced multinomial classifiers with fixed regularization."""
import numpy as np
from scipy.optimize import minimize
from pathlib import Path
from collections import Counter
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s08 import transform,softmax,classify,CLASSES
from zimam_v2.sadeem_patches import DINO_SHA
from zimam_v2.sadeem_materials import S07_SHA
p=Path('.local/sadeem/S08')
q=p/'pairs'
out=p/'selected'
out.mkdir(exist_ok=True)

def fit(x,y,sources,lam):
 n,d=x.shape
 count=Counter(sources)
 groups=Counter(y[list(sources).index(k)] for k in count)
 weights=np.array([1/(3*count[k]*groups[c]) for c,k in zip(y,sources)])
 assert np.isclose(weights.sum(),1)
 labels=np.eye(3)[y]
 def objective(z):
  w=z.reshape(d+1,3)
  probs=softmax(x@w[:-1]+w[-1])
  cost=-(weights[:,None]*labels*np.log(probs+1e-15)).sum()+.5*lam*(w[:-1]**2).sum()
  diff=weights[:,None]*(probs-labels)
  g=np.vstack([x.T@diff+lam*w[:-1],diff.sum(0)])
  return cost,g.ravel()
 opt=minimize(objective,np.zeros((d+1)*3),method='L-BFGS-B',jac=True,options={'maxiter':300,'ftol':1.e-11})
 assert opt.success,opt.message
 w=opt.x.reshape(d+1,3)
 return w[:-1],w[-1]

def load(part):
 rows=[];features=[]
 for f in sorted(q.glob('*.json')):
  r=read(f)
  if r[0]['part']!=part:continue
  assert all(t['part']==part for t in r)
  rows.extend(r);features.append(np.load(f.with_suffix('.npy')))
 return rows,np.vstack(features).astype(float)
def run():
 rows,x=load('train')
 y=np.array([CLASSES.index(t['label']) for t in rows])
 sources=np.array([t['source'] for t in rows])
 assert set(sources)==set('train04 train09 train10 train11 train13 train15 S1 U1 T4 T5 T7 D1 D2 F1 M5'.split())
 ok=np.array([t['motion'] is not None for t in rows])
 m=transform([t['motion'] for t in rows if t['motion'] is not None])
 mean=m.mean(0);scale=m.std(0).clip(.08)
 v,b=fit(x,y,sources,.008)
 w,c=fit(((m-mean)/scale).clip(-3,3),y[ok],sources[ok],.14)
 params=dict(visual_w=v,visual_b=b,motion_w=w,motion_b=c,mean=mean,scale=scale)
 val,z=load('valid')
 assert set(t['source'] for t in val).isdisjoint(sources)
 stats=[]
 for mix in [0.,.15,.3,.45,.6]:
  params['mix']=mix
  costs={};counts=Counter()
  for row,vec in zip(val,z,strict=True):
   scores,joint=classify(params,vec,row['motion'])
   a=scores if joint is None else joint
   label=row['label'];i=CLASSES.index(label)
   costs.setdefault(label,[]).append(float(-np.log(a[i])))
   counts[label]+=int(a.argmax()==i)
  loss=float(np.mean([np.mean(k) for k in costs.values()]))
  stats.append(dict(mix=mix,balanced_loss=loss,correct=counts))
 print(stats)
 params['mix']=min(stats[1:],key=lambda t:t['balanced_loss'])['mix']
 file=out/'fusion.npz'
 with file.open('xb') as f:np.savez(f,**params,detector=S07_SHA,backbone=DINO_SHA,classes=CLASSES)
 rec=dict(sha256=sha(file),mix=params['mix'],val=stats,train=Counter(t['label'] for t in rows),usable=Counter(t['label'] for t in rows if t['motion'] is not None),validation=Counter(t['label'] for t in val),sources=sorted(set(sources.tolist())),files={f.name:sha(f) for f in q.glob('*') if f.stem in set(sources)})
 write(out/'training.json',rec)
 print(rec['sha256'],rec['mix'],rec['train'],rec['usable'],rec['validation'])
if __name__=='__main__':run()
