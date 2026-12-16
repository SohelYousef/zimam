"""All six on an extra flight, kept separate from the historical benchmark."""
from pathlib import Path
import cv2
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import detect
from zimam_v2.sadeem_motion import Assisted,WEAK,remap,crop
from zimam_v2.core import ReviewEngine,Detection
from zimam_v2.sadeem_s06 import PREVIOUS,S05_SHA
from zimam_v2.sadeem_materials import S06_SHA,fire_candidates,regions
from zimam_v2.video import load_model,complete_video
p=Path('.local/sadeem/S06')
source=read(p/'media/M6.json')
weights={**PREVIOUS,'S05':S05_SHA,'S06':S06_SHA}
assert sha(Path(source['path']))==source['sha256']
cv2.setNumThreads(2)
fps=source['fps'];stride=round(fps/3)
models={k:load_model('sadeem',p/('selected/weights/best.pt' if k=='S06' else 'backups/'+k+'.pt'),**({k.lower():True} if k!='v1' else {})) for k in weights}
engines={k:ReviewEngine('sadeem','M6') for k in models}
modes={k:Assisted(engines[k]) for k in ['S04','S05','S06']}
def pred(frames,score):
 out=models['S06'].predict(frames,imgsz=640,device='0',conf=score,half=False,augment=False,save=False,iou=.7,verbose=False)
 return [[Detection(r.names[int(c)],float(s),tuple(b)) for c,s,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxyn.tolist(),strict=True)] for r in out]
queue=[];samples=[]
events={k:[] for k in models}
def flush():
 frames=[im for _,im in queue]
 raw=pred(frames,WEAK)
 det={k:detect(m,frames,'0',WEAK if k in modes else .35) for k,m in models.items() if k!='S06'}
 det['S06']=[fire_candidates(ds) for ds in raw]
 for j,(idx,im) in enumerate(queue):
  now=idx/fps
  samples.append(dict(frame=idx,regions=regions(raw[j],.35)))
  for k,m in models.items():
   if k in modes:
    mode=modes[k]
    mode.motion.update(im,now)
    rect=mode.motion.window()
    extra=[]
    if rect:
     tile,xy=crop(im,rect)
     zoom=fire_candidates(pred([tile],.23)[0]) if k=='S06' else detect(m,[tile],'0',.23)[0]
     extra=[remap(d,xy) for d in zoom]
    result,_=mode.step(now,det[k][j],extra,directional=True)
   else:result=engines[k].step(now,det[k][j])
   events[k].extend(result)
 queue.clear()
cap=cv2.VideoCapture(source['path'])
i=0
try:
 while cap.grab():
  if i%stride==0:
   ok,im=cap.retrieve()
   assert ok
   queue.append((i,im))
   if len(queue)==6:flush()
  i+=1
 if queue:flush()
finally:cap.release()
assert complete_video(source['path'],i,source['frames'])
for k in weights:
 events[k].extend(modes.get(k,engines[k]).finish())
 events[k]=[x for x in events[k] if x['event']=='review_requested']
print(i,len(samples),{k:len(x) for k,x in events.items()})
write(p/'comparison/clouds.json',dict(source=source,weights=weights,requests=events,samples=samples))
