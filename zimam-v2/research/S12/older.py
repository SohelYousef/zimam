"""Apply previous decision rules to the same fresh frames. S05 scene tags are advisory."""
from pathlib import Path
import sys,cv2,gc
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_motion import Assisted,remap,crop
from zimam_v2.sadeem_materials import fire_candidates
from zimam_v2.video import load_model
p=Path('.local/sadeem/S12')
q=p/'evidence'
cv2.setNumThreads(2)
def run(key):
 out=q/(key+'-older.json')
 src=read(p/'media'/(key+'.json'))
 assert sha(Path(src['path']))==src['sha256'] and src['fps'] in (30,1)
 stride=max(1,round(src['fps']/3))
 cap=cv2.VideoCapture(src['path'])
 frames=[]
 n=0
 while cap.grab():
  if n%stride==0:
   ok,frame=cap.retrieve()
   assert ok
   frames.append(frame)
  n+=1
 cap.release()
 assert n==src['frames']
 result={}
 for name in ['v1','S02','S03','S04','S05','S06']:
  model=load_model('sadeem',p.parent/'S11/backups'/(name+'.pt'),**({name.lower():True} if name!='v1' else {}))
  def detect(ims,threshold):
   for pred in model.predict(ims,imgsz=640,conf=threshold,device='0',half=False,save=False,verbose=False,iou=.7):
    dets=[Detection(pred.names[int(c)],s,tuple(b)) for c,s,b in zip(pred.boxes.cls.tolist(),pred.boxes.conf.tolist(),pred.boxes.xyxyn.tolist(),strict=True)]
    yield fire_candidates(dets) if name=='S06' else dets
  eng=ReviewEngine('sadeem',key)
  aid=Assisted(eng) if name in ['S04','S05','S06'] else None
  events=[]
  for i in range(0,len(frames),6):
   for j,dets in enumerate(detect(frames[i:i+6],.12 if aid else .35)):
    now=(i+j)*stride/src['fps']
    if aid:
     aid.motion.update(frames[i+j],now)
     win=aid.motion.window()
     extra=[]
     if win:
      tile,extent=crop(frames[i+j],win)
      extra=[remap(d,extent) for d in next(detect([tile],.23))]
     events.extend(aid.step(now,dets,extra,directional=True)[0])
    else:events.extend(eng.step(now,dets))
  events.extend((aid or eng).finish())
  result[name]=[e for e in events if e['event']=='review_requested']
  print(key,name,len(result[name]),flush=True)
  del model
  gc.collect()
 write(out,dict(sha256=src['sha256'],n=len(frames),results=result))
for k in sys.argv[1:]:run(k)
