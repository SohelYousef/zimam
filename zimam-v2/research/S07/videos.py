"""Pair the immutable historical logs with the S07 review pipeline."""
from pathlib import Path
import cv2
from zimam_v2.core import ReviewEngine,Detection
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_motion import Assisted,WEAK,remap,crop
from zimam_v2.sadeem_s06 import PREVIOUS,S05_SHA
from zimam_v2.sadeem_s07 import protect,S07_SHA
from zimam_v2.sadeem_materials import regions,fire_candidates,S06_SHA
from zimam_v2.video import load_model,complete_video

p=Path('.local/sadeem/S07')
prev=p.parent/'S06'
q=p/'comparison'
q.mkdir(exist_ok=True)
cv2.setNumThreads(2)
protect(p)
weights={**PREVIOUS,'S05':S05_SHA,'S06':S06_SHA}
model=load_model('sadeem',p/'finetune/weights/best.pt',s07=True)

def detect(frames,score):
 out=model.predict(frames,imgsz=640,device='0',conf=score,half=False,augment=False,save=False,iou=.7,verbose=False)
 return [[Detection(r.names[int(c)],float(s),tuple(b)) for c,s,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxyn.tolist(),strict=True)] for r in out]

def run(key,src):
 filename=q/('clip-'+key+'.json')
 log=read(prev/'comparison'/filename.name) if key!='M6' else read(prev/'comparison/clouds.json')
 if key=='M6':
  log.update(sha256=log['source']['sha256'],fps=src['fps'],frames=src['frames'],stride=10,results=log['requests'])
 assert log['sha256']==src['sha256']==sha(Path(src['path'])) and log['weights']==weights
 if filename.exists():
  assert read(filename)['weights']==dict(**weights,S07=S07_SHA)
  return
 fps=src['fps']
 stride=max(1,round(fps/3))
 assert log['stride']==stride and fps==log['fps']
 cap=cv2.VideoCapture(src['path'])
 mode=Assisted(ReviewEngine('sadeem',key))
 events=[]; samples=[]; batch=[]
 def flush():
  preds=detect([im for i,im in batch],WEAK)
  for (i,frame),dets in zip(batch,preds,strict=True):
   now=i/fps
   mode.motion.update(frame,now)
   window=mode.motion.window()
   extra=[]
   if window:
    tile,extent=crop(frame,window)
    extra=[remap(d,extent) for d in fire_candidates(detect([tile],.23)[0])]
   visible,trace=mode.step(now,fire_candidates(dets),extra,directional=True)
   events.extend(visible)
   samples.append(dict(frame=i,regions=regions(dets,.35),motion=trace))
  batch.clear()
 total=0
 try:
  while cap.grab():
   if total%stride==0:
    ok,im=cap.retrieve()
    assert ok
    batch.append((total,im))
    if len(batch)==6:flush()
   total+=1
  if batch:flush()
 finally:cap.release()
 assert complete_video(src['path'],total,src['frames']) and total==log['frames'],key
 assert [s['frame'] for s in samples]==[s['frame'] for s in log['samples']]
 events.extend(mode.finish())
 results={**log['results'],'S07':[e for e in events if e['event']=='review_requested']}
 write(filename,dict(source=key,sha256=src['sha256'],weights=dict(**weights,S07=S07_SHA),results=results,samples=samples,stride=stride,frames=total,fps=fps))
 print(key,len(samples),{k:[len(rr),rr[0]['time_s']] if rr else [] for k,rr in results.items()},flush=True)
run('M6',read(prev/'media/M6.json'))
for k,src in {**videos(p.parent/'S04'),**read(p.parent/'S05/fresh.json')}.items():run(k,src)
