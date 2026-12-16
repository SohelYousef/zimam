"""Paired replay. Cache features without predictions by the new model."""
from pathlib import Path
import cv2,numpy as np,sys
from zimam_v2.core import ReviewEngine,Detection
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_motion import Assisted,WEAK,remap,crop
from zimam_v2.sadeem_s08 import select,motion_vector,spatial
from zimam_v2.sadeem_patches import visual
from zimam_v2.sadeem_materials import regions,S07_SHA
from zimam_v2.video import load_model,complete_video
p=Path('.local/sadeem/S08')
old=p.parent/'S07'
q=p/'evidence'
q.mkdir(exist_ok=True)
cv2.setNumThreads(2)
model=load_model('sadeem',p/'backups/S07.pt',s07=True)
net=visual(p/'backups/dino','cuda')

def detect(frames,score):
 out=model.predict(frames,imgsz=640,device='0',conf=score,half=False,augment=False,save=False,iou=.7,verbose=False)
 return [[Detection(r.names[int(c)],float(s),tuple(b)) for c,s,b in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxyn.tolist(),strict=True)] for r in out]

def run(key,src):
 filename=q/(key+'.json')
 if filename.exists():return
 prior=old/'comparison'/('clip-'+key+'.json')
 log=read(prior) if prior.exists() else None
 assert sha(Path(src['path']))==src['sha256']
 fps=src['fps']
 stride=max(1,round(fps/3))
 if log:assert log['sha256']==src['sha256'] and stride==log['stride'] and log['weights']['S07']==S07_SHA
 cap=cv2.VideoCapture(src['path'])
 mode=Assisted(ReviewEngine('sadeem',key))
 events=[]; samples=[]; batch=[];features=[]
 def flush():
  preds=detect([im for i,im in batch],WEAK)
  for (i,frame),dets in zip(batch,preds,strict=True):
   now=i/fps
   mode.motion.update(frame,now)
   window=mode.motion.window()
   extra=[]
   if window:
    tile,extent=crop(frame,window)
    extra=[remap(d,extent) for d in detect([tile],.23)[0] if d.label in ('smoke','flame')]
   chosen,trace,flames=select(mode,dets,extra)
   events.extend(mode.review.step(now,chosen))
   records=[]
   if chosen:
    z=spatial(net,frame,[d.box for d in chosen])
    for d,v in zip(chosen,z,strict=True):
     records.append(dict(index=len(features),box=d.box,score=d.score,flame=d.box in flames,motion=motion_vector(mode.motion,d.box)))
     features.append(v)
   samples.append(dict(frame=i,quality=mode.motion.quality,regions=regions(dets,.35),candidates=records))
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
 assert complete_video(src['path'],total,src['frames']), (key,total,src['frames'])
 events.extend(mode.finish())
 requests=[e for e in events if e['event']=='review_requested']
 if log:
  assert total==log['frames'] and [s['frame'] for s in samples]==[s['frame'] for s in log['samples']]
  assert [x['time_s'] for x in requests]==[x['time_s'] for x in log['results']['S07']],key
 np.save(q/(key+'.npy'),np.asarray(features))
 write(filename,dict(source=key,path=src['path'],sha256=src['sha256'],s07=requests,samples=samples,stride=stride,frames=total,fps=fps))
 print(key,total,len(features),len(requests),flush=True)
index={**videos(p.parent/'S04'),**read(p.parent/'S05/fresh.json'),'M6':read(p.parent/'S06/media/M6.json')}
if len(sys.argv)==1:
 for k,src in index.items():run(k,src)
else:
 for k in sys.argv[1:]:run(k,read(p/'media'/(k+'.json')))
