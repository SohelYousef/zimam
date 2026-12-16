from zimam_v2.display.prepare import build
from zimam_v2.display.worker import Pipeline,frames
from zimam_v2.display.common import check_events,check_row
from pathlib import Path
import cv2,json,torch,time
p=Path('.local/sadeem/S13')
build('sadeem',0,1,15)
pipe=Pipeline('sadeem','cuda')
for key,path in [('brush',p/'brush.mp4'),('front',p/'front.mp4'),('user',Path('SADEEM-Inbox/01-smoke/1.mp4'))]:
 pipe.reset();pipe.select_version("S13")
 out=[];cap=cv2.VideoCapture(str(path))
 for i,t,im,*_ in frames(cv2,cap,'sadeem'):
  then=time.monotonic()
  boxes,events=pipe.step(im,t)
  for b in boxes:check_row(b)
  check_events(events)
  out.append(dict(frame=i,at=t,boxes=boxes,events=events,ms=round(1000*(time.monotonic()-then),2)))
  if i%600==0:print(key,i,flush=True)
 cap.release()
 (p/(key+'-live.json')).write_text(json.dumps(out))
 print('Alerts',[(e['time_s'],e['event']) for r in out for e in r['events'] if 'incident_id'in e],flush=True)
pipe.reset();pipe.select_version("S12")
cap=cv2.VideoCapture('.local/sadeem/S12/media/PALE12.mp4')
print('back to S12',[e['time_s']for i,t,im,*_ in frames(cv2,cap,'sadeem') for e in pipe.step(im,t)[1] if e['event']=='review_requested'])
cap.release()
