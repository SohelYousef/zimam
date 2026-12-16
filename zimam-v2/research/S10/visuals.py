"""Display only sampled frames. Keep references, S09 boxes and S10 track IDs distinct."""
import cv2,numpy as np,subprocess,json
from merge import p,read,box
cv2.setNumThreads(2)
out=p/'views';out.mkdir(exist_ok=True)
data=read(p/'results.json')
views={}
def render(k):
 d=read(p/'release'/(k+'.json'))
 from pathlib import Path
 original=read(Path(d['source_log']))
 cap=cv2.VideoCapture(d['path']);n=-1
 frames=[]
 for s,r in zip(d['samples'],original['samples'],strict=True):
  while n<s['frame']:
   assert cap.grab();n+=1
  ok,im=cap.retrieve();assert ok
  t=n/d['fps']
  path=out/(k+'-'+str(n)+'.jpg')
  if im.shape[1]>960:im=cv2.resize(im,(960,round(im.shape[0]*960/im.shape[1])),interpolation=3)
  assert cv2.imwrite(str(path),im,[1,89])
  base=[dict(label=a['label'],box=a.get('box_xyxy',a.get('box'))) for a in r['primary']+r['extras'] if a['label'] in ['smoke','steam']]
  frames.append(dict(t=round(t,4),im=path.relative_to(p).as_posix(),base=base,tracks=s['S10'],truth=box(k,t),motion=s['camera']))
 cap.release();views[k]=frames
for k in ['RAW2','EDGE2','NX2','RIVER','MEADOW','NX3','RAW3','IG4','IG1','AZ1','AZ2','AZ3','S7','G02']:
 render(k)
 print(k,len(views[k]),flush=True)
(p/'views.json').write_text(json.dumps(views,separators=(',',':')),'utf8')
def text(a,txt,x,y,size=.58,c=(250,245,230)):
 cv2.putText(a,txt,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,1,cv2.LINE_AA)
def rect(a,b,c,thick=2):
 h,w=a.shape[:2]
 x,y,u,v=np.rint(np.array(b)*[w-1,h-1,w-1,h-1]).astype(int)
 cv2.rectangle(a,(x,y),(u,v),c,thick)
 return x,y
def video():
 enc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1536x576','-r','3','-i','-','-an','-vf','fps=24','-pix_fmt','yuv420p','-c:v','libx264','-crf','16','-threads','3','-preset','veryfast',str(p/'S10-tracks.mp4')],stdin=subprocess.PIPE)
 for k in ['RAW2','RAW3']:
  for s in views[k]:
   a=np.full((576,1536,3),(37,39,16),np.uint8)
   thumb=cv2.resize(cv2.imread(str(p/s['im'])),(768,432),interpolation=3)
   for j,name in enumerate(['S09','S10']):
    x=768*j;pic=thumb.copy()
    for v in s['base']:rect(pic,v['box'],(255,198,67) if v['label']=='smoke' else (245,110,240))
    if j:
     for r in s['tracks']:
      color=(64,246,148) if r['confirmed'] else (50,195,250)
      xx,yy=rect(pic,r['box_xyxy'],color,3)
      xx=min(xx,700);yy=max(yy,22)
      cv2.rectangle(pic,(xx,yy-21),(xx+58,yy),color,-1)
      text(pic,'#'+str(r['track_id']),xx+4,yy-5,.52,(12,32,26))
    a[78:510,x:x+768]=pic
    text(a,name+('  /  MOTION TRACKS' if j else '  /  PARENT'),x+25,35,.70)
    req=data['clips'][k]['versions'][name].get('time')
    status='No review yet' if req is None or req>s['t'] else f'First review at {req:.2f} s'
    text(a,status,x+473,35,.58,(77,216,250))
   cv2.line(a,(767,0),(767,510),(5,25,25),2)
   text(a,k+'  |  '+('Held-out excerpt' if k=='RAW2' else 'Development only - first request off target')+'  |  '+str(round(s['t'],2))+' s',25,64,.54)
   text(a,'Cyan: S09 smoke    Pink: steam    Yellow: tentative    Green: repeated observation    |    Review only',25,537,.55)
   text(a,'Wang et al. / IGNITE  |  CC BY 4.0  |  RGB excerpts resized and annotated at 3 samples/s  |  ZIMAM',25,562,.49,(188,206,181))
   enc.stdin.write(a.tobytes())
 enc.stdin.close();assert not enc.wait()
 cap=cv2.VideoCapture(str(p/'S10-tracks.mp4'))
 assert cap.get(7)==480 and cap.get(5)==24 and cap.read()[0]
 cap.release()
if not (p/'S10-tracks.mp4').exists():video()
