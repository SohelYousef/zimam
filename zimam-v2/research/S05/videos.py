"""Compare historical recordings with S04's verified log and test new ones across all five."""
from pathlib import Path
import sys
import cv2
from zimam_v2.core import ReviewEngine
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import detect,videos
from zimam_v2.sadeem_motion import Assisted,WEAK,remap,crop
from zimam_v2.sadeem_scene import SceneModel,describe,S05_SHA,SCENE_SHA
from zimam_v2.sadeem_s05 import PREVIOUS,protect
from zimam_v2.video import load_model,complete_video
p=Path('.local/sadeem/S05')
old=p.parent/'S04'
q=p/'comparison'
cv2.setNumThreads(2)
protect(p)
models={}
if 'fresh' in sys.argv:
 for key in PREVIOUS:
  models[key]=load_model('sadeem',p/'backups'/(key+'.pt'),s02=key=='S02',s03=key=='S03',s04=key=='S04')
models['S05']=load_model('sadeem',p/'finetune/weights/best.pt',s05=True)
scene=SceneModel(models['S05'],p/'scene/classes.pt','cuda:0')
weights=dict(**PREVIOUS,S05=S05_SHA)
def run(key,src,historical):
 filename=q/('clip-'+key+'.json')
 if filename.exists():
  data=read(filename)
  assert data['weights']==weights and data['sha256']==sha(Path(src['path']))
  return
 fps=src['fps']
 stride=max(1,round(fps/3))
 cap=cv2.VideoCapture(src['path'])
 engines={k:ReviewEngine('sadeem',key) for k in models}
 modes={k:Assisted(e) for k,e in engines.items() if k in ['S04','S05']}
 events={k:[] for k in models}
 samples=[]
 batch=[]
 def flush():
  frames=[im for i,im in batch]
  preds={k:detect(m,frames,'0',WEAK if k in modes else .35) for k,m in models.items()}
  scores=scene.classify(frames)
  for j,(i,frame) in enumerate(batch):
   now=i/fps
   record=dict(frame=i,**describe(scores[j]))
   for name,eng in engines.items():
    if name in modes:
     mode=modes[name]
     mode.motion.update(frame,now)
     window=mode.motion.window()
     extra=[]
     if window:
      tile,extent=crop(frame,window)
      extra=[remap(d,extent) for d in detect(models[name],[tile],'0',.23)[0]]
     visible,trace=mode.step(now,preds[name][j],extra,directional=True)
     if name=='S05':record['evidence']=trace
    else:visible=eng.step(now,preds[name][j])
    events[name].extend(visible)
   samples.append(record)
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
 assert complete_video(src['path'],total,src['frames']),key
 results={}
 for k,engine in engines.items():
  events[k].extend(modes.get(k,engine).finish())
  results[k]=[r for r in events[k] if r['event']=='review_requested']
 if historical:
  log=read(old/'comparison'/('clip-'+key+'.json'))
  s4=read(old/'comparison/directional-confirmed.json')[key]
  assert log['sha256']==src['sha256'] and log['weights']==PREVIOUS and s4['same']
  assert [r['frame'] for r in samples]==[r['frame'] for r in log['samples']]
  for k in PREVIOUS:
   results[k]=(s4 if k=='S04' else log['results'][k])['requests']
 write(filename,dict(source=key,sha256=src['sha256'],weights=weights,classes=SCENE_SHA,results=results,
                     samples=samples,stride=stride,frames=total,fps=fps,historical=historical))
 print(key,len(samples),{k:[len(rr),rr[0]['time_s']] if rr else [] for k,rr in results.items()},flush=True)
if 'fresh' in sys.argv:
 for k,src in read(p/'fresh.json').items():
  assert src['sha256']==sha(Path(src['path']))
  run(k,src,False)
else:
 for k,src in videos(old).items():run(k,src,True)
