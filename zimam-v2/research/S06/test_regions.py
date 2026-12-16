from pathlib import Path
import cv2
from zimam_v2.sadeem_regions import RegionModel,REGION_SHA
from zimam_v2.sadeem_materials import NAMES
from zimam_v2.sadeem_compare import read,write,summarize
p=Path('.local/sadeem/S06')
model=RegionModel(p/'regions/boxes.pt',device='cuda:0')
test=read(p/'comparison/materials.json')['rows']
train=read(p/'comparison/training.json')
data={}
for group,samples in [('test',test),('train',train)]:
 for i in range(0,len(samples),5):
  batch=samples[i:i+5]
  outs=model.predict([cv2.imread(str(p/'data'/group/'images'/(r['name']+'.jpg'))) for r in batch])
  for r,x in zip(batch,outs,strict=True):data[r['name']]=x
stats={}
for k in NAMES:
 stats[k]=summarize([dict(reference=[b['box'] for b in r['refs'] if b['label']==k],predictions=[a for a in data[r['name']] if a['label']==k]) for r in test])
 print(k,stats[k]['tp'],stats[k]['fp'],stats[k]['fn'])
for src in sorted(set(r['source'] for r in test)):
 print(src,{k:sum(any(a['label']==k for a in data[r['name']]) for r in test if r['source']==src) for k in NAMES})
write(p/'comparison/regions.json',dict(sha256=REGION_SHA,threshold=model.threshold,stats=stats,predictions=data))
