"""Use only training sources to build context prototypes for fast review. Validation is read only."""
from pathlib import Path
import numpy as np,torch
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s10 import MIST_SHA
p=Path('.local/sadeem/S10');cache=p.parent/'S09/learn'
base=read(cache/'data.json');extra=read(p/'train/labels.json')
rows=base+extra
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(.00001)
def context(x):return unit(x.astype('float32').mean((2,3)))
x=np.vstack([context(np.load(cache/f'{j:04d}.npy')) for j in range(0,len(base),8)]+[context(np.load(p/'train/new.npy',mmap_mode='r'))])
smoke=np.array([any(a[0]==0 for a in r['labels']) for r in rows])
new=np.arange(len(rows))>=len(base)
train=np.array([r['split']=='train' for r in rows])
pos=x[smoke & new & train];neg=x[~smoke & train]
assert len(pos)==111 and len(neg)==247
out=p/'selected/context.npz'
with out.open('xb') as fh:np.savez(fh,positive=pos,negative=neg,mist=MIST_SHA)
def scores(v,ref):
 z=v@ref.T
 return np.sort(z,axis=1)[:,-4:].mean(1)
a=scores(x,pos);b=scores(x,neg)
for name,ids in [('val smoke',~train & smoke),('val other',~train & ~smoke)]+[(k,np.array([r['source']==k for r in rows])) for k in ['IG4','IG1','AZ1','AZ2','AZ3']]:
 print(name, np.round(np.quantile(a[ids],[0,.1,.5,1]),3),np.round(np.quantile((a-b)[ids],[0,.1,.5,1]),3))
print(sha(out))
