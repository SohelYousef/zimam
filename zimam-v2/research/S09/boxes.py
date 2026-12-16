"""Test actual region localization, ignoring classification on supplied crops."""
from pathlib import Path
from collections import Counter
import cv2
from zimam_v2.sadeem_compare import read,write,match
from zimam_v2.sadeem_s08 import Fusion
from zimam_v2.sadeem_s09 import Inspector,additions
from zimam_v2.core import Policy,Detection
p=Path('.local/sadeem/S09')
old=p.parent/'S07/comparison'
src=read(old/'materials.json')
names=list(src['weights'])+['S08','S09']
data=src['previous']+[x for x in src['mixed'] if x['source']!='val05']
assert len(data)==72
net=Inspector(p/'selected',Fusion(p/'selected',Policy(),'cuda'),'cuda')
cv2.setNumThreads(2)
for j in range(0,len(data),6):
 group=data[j:j+6]
 preds=net.predict([cv2.imread(r['file']) for r in group])
 for r,generated in zip(group,preds,strict=True):
  r['outputs']['S08']=r['outputs']['S07']
  v=[Detection(t['label'],t['score'],tuple(t['box'])) for t in r['outputs']['S08']]
  r['outputs']['S09']=r['outputs']['S08']+[vars(d) for d in additions(generated,v)]
def metric(rows,key,target):
 tp=fp=fn=flag=hits=0
 for row in rows:
  marks=[o['box'] for o in row['refs'] if o['label']==target]
  selected=[o for o in row['outputs'][key] if o['label']==target or (target=='smoke' and o['label']=='Fire-Smoke')]
  m=match(marks,selected)
  tp+=m['tp'];fp+=m['fp'];fn+=m['fn'];hits+=int(m['tp']>0);flag+=int(bool(selected))
 return dict(tp=tp,fp=fp,fn=fn,flagged=flag,localized=hits,n=len(rows))
result={}
for tag,group,kind in [('low',[r for r in data if r.get('light')],'smoke'),('steam',[r for r in data if r['source']=='G03'],'steam'),('smoke_as_steam',[r for r in data if any(t['label']=='smoke' for t in r['refs'])],'steam'),('smoke_all',data,'smoke')]:
 result[tag]={k:metric(group,k,kind) for k in names}
 print(tag,[(k,t['tp'],t['fp'],t['flagged']) for k,t in result[tag].items()],flush=True)
v=read(p/'final/WA8.json')
WA=[]
for r in read(p.parent/'S08/comparison/verified/roi-WA8.json'):
 t=next(s for s in v['samples'] if s['frame']==r['frame'])
 prime=[dict(box=m['box_xyxy'],score=m['score'],label=m['label']) for m in t['primary']]
 WA.append(dict(source='WA8',frame=r['frame'],refs=[dict(box=r['box'],label='steam')],outputs={'S08':prime,'S09':prime+t['extras']}))
result['WA8']={k:metric(WA,k,'steam') for k in ['S08','S09']}
print(result['WA8'])
write(p/'final-boxes.json',dict(rows=data,wa=WA,summary=result))
