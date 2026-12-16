"""Show train-only predictions separately from the paired tests."""
import csv
from pathlib import Path
from zimam_v2.sadeem_compare import reference,write,match
from zimam_v2.sadeem_materials import NAMES
from zimam_v2.video import load_model
from images import predict
p=Path('.local/sadeem/S06')
model=load_model('sadeem',p/'selected/weights/best.pt',s06=True)
items=list(csv.DictReader((p/'data/manifest.csv').open()))
chosen=[]
for key,kind in [('M5','fog'),('F1','fog'),('D1','dust'),('D2','dust'),('T4','steam'),('T5','steam'),('T7','steam'),('train10','smoke'),('train13','smoke'),('train06','flame')]:
 candidates=[r for r in items if r['source_id']==key and r['split']=='train' and not int(r['detail'])]
 rows=[]
 for r in candidates[::max(1,len(candidates)//6)]:
  f=p/'data/train/images'/(r['name']+'.jpg')
  l=p/'data/train/labels'/(r['name']+'.txt')
  refs=[dict(label=NAMES[int(v.split()[0])],box=b) for v,b in zip(l.read_text().splitlines(),reference(l),strict=True)]
  pred=predict(model,f)
  hit=match([b['box'] for b in refs if b['label']==kind],[b for b in pred if b['label']==kind])['tp']
  rows.append((hit,len(pred),dict(name=f.stem,source=key,refs=refs,outputs={'S06':pred})))
 a=max(rows,key=lambda x:(x[0],x[1]))
 print(key,a[0],a[1])
 chosen.append(a[2])
write(p/'comparison/training.json',chosen)
