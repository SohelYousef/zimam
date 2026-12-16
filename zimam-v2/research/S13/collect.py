import cv2,json,hashlib
from pathlib import Path
from zimam_v2.display.worker import Pipeline,frames
p=Path('.local/sadeem/S13')
m=Pipeline('sadeem','cuda')
src=Path('SADEEM-Inbox/01-smoke/1.mp4')
cap=cv2.VideoCapture(str(src))
log=[]
for i,t,im,*_ in frames(cv2,cap,'sadeem'):
 b,e=m.step(im,t)
 log.append(dict(frame=i,at=t,boxes=b,events=e,camera=m.moving.trace['camera']))
 if i%500==0:print(i,len(b),flush=True)
cap.release()
assert len(log)==393
print('alerts',[round(r['at'],2)for r in log for e in r['events']if e['event']=='review_requested'])
(p/'user.json').write_text(json.dumps(log))
