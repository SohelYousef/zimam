"""End-to-end check of the optional directional mode, independent of cached scores."""
from pathlib import Path
import cv2
from zimam_v2.sadeem_four import videos,detect
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.video import load_model,complete_video,S04_SHA
from zimam_v2.sadeem_motion import Assisted,WEAK,remap,crop
from zimam_v2.core import ReviewEngine
cv2.setNumThreads(2)
p=Path('.local/sadeem/S04')
q=p/'comparison'
net=load_model('sadeem',p/'finetune/weights/best.pt',s04=True)
ref=read(q/'directional-eval.json')
summary={}
for key,src in videos(p).items():
 cap=cv2.VideoCapture(src['path'])
 mode=Assisted(ReviewEngine('sadeem',key))
 events=[]
 log=read(q/f'clip-{key}.json')
 assert log['weights']['S04']==S04_SHA and log['sha256']==src['sha256']
 batch=[]
 def flush():
  detections=detect(net,[v[1] for v in batch],"0",WEAK)
  for (i,frame),dets in zip(batch,detections,strict=True):
   now=i/src['fps']
   mode.motion.update(frame,now)
   window=mode.motion.window()
   extra=[]
   if window is not None:
    tile,extent=crop(frame,window)
    extra=[remap(d,extent) for d in detect(net,[tile],"0",.23)[0]]
   emitted,trace=mode.step(now,dets,extra,directional=True)
   events.extend(emitted)
  batch.clear()
 total=0
 while cap.grab():
  if total%log['stride']==0:
   ok,img=cap.retrieve()
   assert ok
   batch.append((total,img))
   if len(batch)==6:flush()
  total+=1
 if batch:flush()
 cap.release()
 events.extend(mode.finish())
 assert total==log['frames'] and complete_video(src['path'],total,src['frames'])
 wanted=[{k:v for k,v in row.items() if k!='case_id'} for row in ref[key]['events']]
 got=[{k:v for k,v in row.items() if k!='case_id'} for row in events]
 same=got==wanted
 requests=[v for v in events if v['event']=='review_requested']
 print(key,same,[r['time_s'] for r in requests],flush=True)
 summary[key]=dict(same=same,events=events,requests=requests,source_log=sha(q/f'clip-{key}.json'))
write(q/'directional-confirmed.json',summary)
