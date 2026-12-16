"""Re-score the exact original candidates in the DETAIL log, without new YOLO runs."""
from pathlib import Path
import cv2
from zimam_v2.sadeem_compare import read,write,summarize,sha
from zimam_v2.sadeem_four import videos
from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_motion import Assisted
from zimam_v2.sadeem_context import Verifier,CONTEXT_SHA
from zimam_v2.video import load_model,S04_SHA,complete_video

p=Path('.local/sadeem/S04')
q=p/'comparison'
net=load_model("sadeem",p/'finetune/weights/best.pt',s04=True)
net.model.to('cuda:0').eval().fuse(verbose=False)
gate=Verifier(net,p/'context.json')
cv2.setNumThreads(2)
results={}
for key,src in videos(p).items():
 log=read(q/f'clip-{key}.json')
 assert log['weights']['S04']==S04_SHA and log['sha256']==src['sha256']
 cap=cv2.VideoCapture(src['path'])
 base=Assisted(ReviewEngine('sadeem',key))
 mode=Assisted(ReviewEngine('sadeem',key))
 old=[];events=[];samples=[]
 cur=-1
 for sample in log['samples']:
  idx=sample['frame']
  now=idx/log['fps']
  selected=[Detection("Fire-Smoke",d["score"],tuple(d["box"])) for d in sample['raw'] if d['score']>=.35]
  for d in sample['detail']:
   score=d['confidence']
   if d["kind"]=="motion":
    score=next(raw['score'] for raw in sample['raw'] if raw['box']==d['box'])
   selected.append(Detection("Fire-Smoke",score,tuple(d["box"])))
  old.extend(base.review.step(now,selected))
  if selected:
   while cur<idx:
    assert cap.grab()
    cur+=1
   ok,img=cap.retrieve()
   assert ok
   selected,trace=gate.screen(img,selected)
   samples.append(dict(frame=idx,regions=trace))
  events.extend(mode.review.step(now,selected))
 cap.release()
 old.extend(base.finish())
 events.extend(mode.finish())
 assert [r['time_s'] for r in old if r['event']=='review_requested']==[r['time_s'] for r in log['results']['detail']['requests']]
 requests=[r for r in events if r['event']=='review_requested']
 results[key]=dict(requests=requests,events=events,samples=samples,source_log=sha(q/f'clip-{key}.json'))
 print(key,len(requests),[r["time_s"] for r in requests[:2]],flush=True)
rows=[]
for group in ['new','web','prior']:
 for row in read(q/f'S04-{group}.json')['rows']:
  dets=[Detection("Fire-Smoke",d['score'],tuple(d['box'])) for d in row['predictions']]
  keep,trace=gate.screen(cv2.imread(str(q/group/'test/images'/row['file'])),dets)
  rows.append(dict(file=row['file'],group=group,reference=row['reference'],predictions=[dict(box=d.box,score=d.score) for d in keep],trace=trace))
  if len(dets)>len(keep):print(row['file'],len(dets),len(keep),flush=True)
print(summarize(rows))
write(q/'context-eval.json',dict(filter=CONTEXT_SHA,weights=S04_SHA,videos=results,rows=rows,summary=summarize(rows)))
