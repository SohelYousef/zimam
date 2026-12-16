"""Compute network outputs once per source. No tracking decisions here."""
from pathlib import Path
import sys,cv2,torch
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s10 import Mist,Camera,Context,CONTEXT_SHA,MIST_SHA
from zimam_v2.sadeem_patches import visual,encode
from zimam_v2.sadeem_s08 import load_params
p=Path('.local/sadeem/S11');old=p.parent/'S09'
q=p/'inference';q.mkdir(exist_ok=True)
cv2.setNumThreads(2)
bundle=p/'selected'
params=load_params(bundle/'fusion.npz')
net=visual(bundle/'dino','cuda')
head=Mist(bundle,params,'cuda')
context=Context(bundle,'cuda')
parent=Mist(bundle,params,'cuda',ablate=True)
def collect(k):
 fn=q/(k+'.json')
 if fn.exists():return
 path=old/'final'/(k+'.json')
 if not path.is_file():path=p/'parentlog'/(k+'.json')
 log=read(path)
 assert sha(Path(log['path']))==log['sha256']
 wanted={s['frame'] for s in log['samples']}
 cap=cv2.VideoCapture(log['path'])
 camera=Camera()
 records=[];batch=[]
 @torch.inference_mode()
 def flush():
  if not batch:return
  levels=encode(net,[x[1] for x in batch])
  for (i,im),a,b,c in zip(batch,head.predict(levels),parent.predict(levels),context.compare(levels),strict=True):
   records.append(dict(frame=i,camera=camera.update(im),mist=a,parent=b,context=c))
  batch.clear()
 i=0
 while cap.grab():
  if i in wanted:
   ok,im=cap.retrieve();assert ok
   batch.append((i,im))
   if len(batch)==6:flush()
  i+=1
 flush();cap.release()
 assert [r['frame'] for r in records]==[r['frame'] for r in log['samples']]
 write(fn,dict(sha256=log['sha256'],weights=MIST_SHA,context=CONTEXT_SHA,log=path.as_posix(),samples=records))
 print(k,len(records),sum(bool(r['camera']) for r in records),sum(len(r['mist']) for r in records),flush=True)
for k in sys.argv[1:] or reversed(read(old/'results.json')['clips']):collect(k)
