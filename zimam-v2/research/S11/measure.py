"""Evaluate the trained S11 verifier on original RGB without re-running older YOLO weights."""
from pathlib import Path
import cv2,numpy as np,sys,torch
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s09 import features
from zimam_v2.sadeem_s11 import Camera,Quality,candidates,QUALITY_SHA
from zimam_v2.sadeem_patches import visual,encode
from zimam_v2.core import Detection
p=Path('.local/sadeem/S11');old=p.parent/'S10'
out=p/'measurements';out.mkdir(exist_ok=True)
torch.set_num_threads(2);cv2.setNumThreads(2)
quality=Quality(p/'selected')
model=visual(p/'selected/dino','cuda')
def measure(k):
 path=out/(k+'.json')
 if path.exists():return
 origin=old/'release'/(k+'.json')
 if not origin.is_file():origin=p/'s10logs'/(k+'.json')
 d=read(origin)
 a=read(Path(d['source_log']))
 assert sha(Path(d['path']))==d['sha256']==a['sha256']
 cap=cv2.VideoCapture(d['path']);i=-1
 track=Camera();samples=[];batch=[]
 def convert(r):return Detection(r['label'],r['score'],tuple(r.get('box_xyxy',r.get('box'))))
 @torch.inference_mode()
 def flush():
  if not batch:return
  x=features(encode(model,[t[0] for t in batch])).cpu().numpy()
  for (_,s),z in zip(batch,x,strict=True):s['rows']=quality.score(z,s['rows'])
  batch.clear()
 for s,b in zip(d['samples'],a['samples'],strict=True):
  assert s['frame']==b['frame']
  while i<s['frame']:
   assert cap.grab();i+=1
  ok,im=cap.retrieve();assert ok
  ca=track.update(im)
  obs=candidates([convert(t)for t in s['S10']],[convert(t)for t in b['primary']+b['extras']])
  r=dict(frame=i,camera=ca,rows=obs)
  samples.append(r)
  if obs:
   batch.append((im,r))
   if len(batch)==7:flush()
 flush();cap.release()
 write(path,dict(key=k,origin=origin.as_posix(),sha256=d['sha256'],weights=QUALITY_SHA,samples=samples))
 print(k,len(samples),sum(len(s['rows']) for s in samples),sum(bool(s['camera']) for s in samples),flush=True)
for k in sys.argv[1:] or list(read(old/'results.json')['clips']):measure(k)
