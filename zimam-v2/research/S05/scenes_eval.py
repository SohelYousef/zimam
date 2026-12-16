from pathlib import Path
import csv,cv2,torch
import numpy as np
from zimam_v2.sadeem_scene import SceneModel,LABELS,describe,S05_SHA,SCENE_SHA
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.video import load_model
p=Path('.local/sadeem/S05')
q=p/'comparison'
torch.set_num_threads(4)
cv2.setNumThreads(2)
detector=load_model('sadeem',p/'finetune/weights/best.pt',s05=True)
detector.model.to("cuda:0").eval().fuse(verbose=False)
model=SceneModel(detector,p/'scene/classes.pt','cuda:0')
test=[]
prior=read(q/'images.json')['rows']['S05']
for row in prior:
 k=row['file'].split('_')[0]
 label={'P01':'dust','P12':'dust','P03':'fog','P06':'fog','G03':'steam','C2':'clear','B07':'clear','G02':'smoke'}.get(k)
 if not label or k=='G02' and not row['reference']:continue
 f=p.parent/'S04/comparison'/row['group']/'test/images'/row['file']
 test.append((k,label,f))
select={'F3':('fog',[4,8,12,15,18,22,24,29,32,37,42,48]),
        'D3':('dust',[9,12,15,18,21,24,27,30,33,36,39,48]),
        'S3':('smoke',list(range(0,60,5))),
        'T1':('mixed',list(range(6,45,4)))}
for k,(target,nums) in select.items():
 for n in nums:test.append((k,target,p/'scan'/k/f'{n:02}.jpg'))
train=read(p/'scene/train.json')
assert not {r['sha256'] for r in train}&{sha(r[2]) for r in test}
source=read(p/'training_sources.json')
assert not {rec['sha256'] for rec in source.values()}&{read(p/'media'/(k+'.json'))['sha256'] for k in select}
def feature(f):
 a=cv2.resize(cv2.imread(str(f),0),(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)
 return (a-a.mean())/(a.std()+1e-6)
bank=np.array([feature(p/'data/train/images'/r['file']) for r in train])
val=np.array([feature(r[2]) for r in test])
mat=val.reshape(len(val),-1)
similar=max(float((mat@x.reshape(len(x),-1).T).max()/4096) for x in (bank,bank[:,:,::-1]))
print('max grayscale correlation',similar,flush=True)
assert similar<.985
rows=[]
for i in range(0,len(test),12):
 batch=test[i:i+12]
 scores=model.classify([cv2.imread(str(r[2])) for r in batch])
 for (k,label,f),score in zip(batch,scores,strict=True):
  rows.append(dict(key=k,ref=label,path=f.as_posix(),sha256=sha(f),**describe(score)))
from collections import Counter
summary={}
for label in LABELS+('mixed',):
 subset=[r for r in rows if r['ref']==label]
 dist=Counter(r['scene'] for r in subset)
 summary[label]=dict(total=len(subset),correct=dist[label],unsure=sum(r['uncertain'] for r in subset),counts=dict(dist))
 print(label,summary[label],flush=True)
for k in sorted(set(x['key'] for x in rows)):print(k,Counter(x['scene'] for x in rows if x['key']==k))
write(q/'scenes.json',dict(detector=S05_SHA,classes=SCENE_SHA,max_similarity=similar,rows=rows,summary=summary))
