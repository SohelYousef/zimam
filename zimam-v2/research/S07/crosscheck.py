import cv2,numpy as np,csv,json
from pathlib import Path
from collections import defaultdict
p=Path('.local/sadeem/S07')
def vec(f):
 im=cv2.imread(str(f),cv2.IMREAD_REDUCED_GRAYSCALE_8)
 x=cv2.resize(im,(64,36),interpolation=3).ravel().astype('float32')
 x-=x.mean();return x/max(.01,np.linalg.norm(x))
past=[]
for v in ['S02','S03','S04','S05','S06','S07']:
 folder=p.parent/v/'data/train/images'
 past+=list(folder.glob('*.jpg'))
m=json.load(open(p/'comparison/materials.json'))
new=[Path(r['file']) for r in m['previous']+m['mixed']]+[Path(r['file']) for r in json.load(open(p/'comparison/dense.json'))['late']]
new+=sorted((p/'seq/train21').glob('*.jpg'))
old=np.stack([vec(f) for f in past])
corr=np.stack([vec(f) for f in new])@old.T
by=defaultdict(list)
for i,f in enumerate(new):
 k=f.stem.split('_')[0] if 'data' in f.as_posix() else f.parent.name
 by[k].append((float(corr[i].max()),past[corr[i].argmax()].name,f.name))
print(len(past),len(new))
for k,g in by.items():
 print(k,len(g),round(max(g)[0],4),max(g)[1],sum(z[0]>.965 for z in g))
with (p/'crosscheck.csv').open('w',newline='',encoding='utf8') as out:
 w=csv.writer(out);w.writerow(['candidate','prior training image','gray correlation 64x36'])
 for i,f in enumerate(new):w.writerow([f.as_posix(),past[corr[i].argmax()].as_posix(),float(corr[i].max())])
