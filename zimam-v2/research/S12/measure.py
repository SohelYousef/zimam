"""Run the new head on original RGB samples. Keep only scores, not gigabytes of features."""
from pathlib import Path
import cv2,numpy as np,sys,torch
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s12 import LightHead,LIGHT_SHA
from zimam_v2.sadeem_s09 import features
from zimam_v2.sadeem_s11 import Camera,Quality,candidates,StableReview
from zimam_v2.sadeem_patches import visual,encode
from zimam_v2.core import Detection,ReviewEngine
p=Path('.local/sadeem/S12');old=p.parent/'S11'
out=p/'measurements';out.mkdir(exist_ok=True)
torch.set_num_threads(2);cv2.setNumThreads(2)
quality=Quality(p/'selected')
model=visual(p/'selected/dino','cuda')
head=LightHead(p/'selected','cuda')
prior=read(old/'results.json')
def run(k):
 file=out/(k+'.json')
 if file.is_file():
  assert read(file)['model']==LIGHT_SHA
  return
 new=k not in prior['clips']
 origin=p/'s10logs'/(k+'.json') if new else old/'release'/(k+'.json')
 d=read(origin)
 a=read(Path(d['source_log'] if new else read(Path(d['origin']))['source_log']))
 assert sha(Path(d['path']))==d['sha256']==a['sha256']
 cap=cv2.VideoCapture(d['path']);i=-1
 track=Camera();samples=[];batch=[]
 def convert(r):return Detection(r['label'],r['score'],tuple(r.get('box_xyxy',r.get('box'))))
 @torch.inference_mode()
 def flush():
  if not batch:return
  lv=encode(model,[t[0]for t in batch])
  scores=head.predict(lv)
  if new:
   for (_,s),z in zip(batch,features(lv).cpu().numpy(),strict=True):s['obs']=quality.score(z,s['obs'])
  for (_,s),z in zip(batch,scores,strict=True):s['light']=z
  batch.clear()
 for s,b in zip(d['samples'],a['samples'],strict=True):
  assert s['frame']==b['frame']
  while i<s['frame']:
   assert cap.grab();i+=1
  ok,im=cap.retrieve();assert ok
  row=dict(frame=i,material=b['primary']+b['extras']+b['conflicts'])
  if new:
   row.update(camera=track.update(im),obs=candidates([convert(t)for t in s['S10']],[convert(t)for t in b['primary']],[convert(t)for t in b['extras']]))
  samples.append(row);batch.append((im,row))
  if len(batch)==9:flush()
 flush();cap.release()
 if new:
  meta=read(p/'media'/(k+'.json'))
  review=StableReview(ReviewEngine('sadeem',k),quality.cut)
  events=[];before=[]
  for s,b,r in zip(samples,d['samples'],meta['samples'],strict=True):
   now=s['frame']/d['fps']
   regular=[e for e in d['results']['S09'] if abs(e['time_s']-now)<.0001]
   tracks,more=review.step(now,s['camera'],s.pop('obs'),regular)
   events.extend(regular+[e for e in more if e['event']=='review_requested'])
   assert len(r['boxes'])<=1
   before.append(dict(frame=s['frame'],camera=s.pop('camera'),truth=next(iter(r['boxes']),None),S11=tracks))
  review.finish()
  prev=p/'s11logs';prev.mkdir(exist_ok=True)
  origin=prev/(k+'.json')
  if not origin.is_file():write(origin,dict(path=d['path'],sha256=d['sha256'],fps=d['fps'],samples=before,results={**d['results'],'S11':events}))
 write(file,dict(key=k,origin=origin.as_posix(),sha256=d['sha256'],model=LIGHT_SHA,samples=samples))
 print(k,len(samples),'ok',flush=True)
first=['FIR12','CUT12','MOVE12','NX3','RAW3','WA8','T1','WISP11','PASS11','TURN11','YARD11','RAW2','NX2','EDGE2']
for k in sys.argv[1:] or list(dict.fromkeys(first+list(prior['clips'])+[f.stem for f in (p/'s10logs').glob('*.json')])):run(k)
