"""Paired snapshots, decoded at the measured frame indices only."""
from assess import *
import cv2,numpy as np,subprocess
cv2.setNumThreads(2)
out=p/'views';out.mkdir(exist_ok=True)
views={}
example=['RAW2','G02','RAW3','NX3','EDGE2','NX2','IG4','S7','A01','A02','WA8','T1',*fresh]
def generate(k):
 fn=p/'measurements'/(k+'.json')
 if not fn.is_file():return
 log=compute(k,save=False)
 cap=cv2.VideoCapture(log['path']);n=-1
 frames=[]
 for s in log['samples']:
  j=s['frame'];dest=out/f'{k}-{j}.jpg'
  old_image=old/'views'/dest.name
  if old_image.is_file():
   img='../S10/views/'+dest.name
  else:
   img='views/'+dest.name
   if not dest.is_file():
    while n<j:
     assert cap.grab();n+=1
    ok,im=cap.retrieve();assert ok
    h,w=im.shape[:2]
    if w>800:im=cv2.resize(im,(800,round(h*800/w)),interpolation=cv2.INTER_AREA)
    assert cv2.imwrite(str(dest),im,[1,86])
  motion=s['camera']
  frames.append(dict(t=round(j/log['fps'],4),im=img,truth=s['truth'],motion=motion and dict(shift=motion['shift'],method=motion['method']),**{v:[dict(box=r['box_xyxy'],id=r.get('track_id'),confirmed=r.get('confirmed',False))for r in s[v]]for v in ('S10','S11')}))
 cap.release()
 views[k]=frames
 print(k,len(frames),flush=True)
def video():
 movie=p/'S11-tracks.mp4'
 if movie.exists():return
 process=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1536x576','-r','3','-i','-','-an','-vf','fps=24','-pix_fmt','yuv420p','-c:v','libx264','-crf','16','-threads','3','-preset','veryfast',str(movie)],stdin=subprocess.PIPE)
 for key in ['RAW2','RAW3','NX3']:
  for r in views[key]:
   scene=cv2.imread(str(p/r['im']))
   bg=np.full((576,1536,3),(50,40,23),np.uint8)
   def txt(msg,x,y,color=(239,246,242),size=.60):
    cv2.putText(bg,msg,(x,y),0,size,color,1,cv2.LINE_AA)
   for a,v in enumerate(['S10','S11']):
    pic=cv2.resize(scene,(768,432),interpolation=3)
    for z in r[v]:
     x,y,u,b=np.rint(np.multiply(z['box'],[767,431,767,431])).astype(int)
     color=(67,240,136) if z['confirmed'] else (46,193,252)
     cv2.rectangle(pic,(x,y),(u,b),color,2)
     if z['id'] is not None:
      x=min(x,710);y=max(24,y)
      cv2.rectangle(pic,(x,y-22),(x+50,y),color,-1)
      cv2.putText(pic,'#'+str(z['id']),(x+3,y-5),0,.52,(18,43,33),1,cv2.LINE_AA)
    bg[72:504,a*768:(a+1)*768]=pic
    txt(v+'   /   '+('PARENT' if not a else 'VERIFIED TRACKS'),a*768+18,33,size=.77)
    txt('Boxes '+str(len(r[v])),a*768+588,33)
   cv2.line(bg,(767,0),(767,504),(11,24,16),2)
   txt(key+'   |   '+str(r['t'])+' s  |  '+('Development sequence' if key!='RAW2' else 'Previous evaluation sequence'),18,62)
   txt('Yellow: observation   /   Green: repeated evidence   /   Numbers: track IDs   /   Replay for human review',18,534)
   txt('IGNITE - Wang et al.  |  CC BY 4.0  |  RGB resized and annotated  |  3 samples/s (RAW) or 1 sample/s (NX3)',18,561,(192,219,196),.51)
   for _ in range(3 if key=='NX3' else 1):process.stdin.write(bg.tobytes())
 process.stdin.close();assert process.wait()==0
 cap=cv2.VideoCapture(str(movie))
 assert cap.get(7)==1368 and cap.get(5)==24 and cap.read()[0]
 cap.release()
for k in example:generate(k)
if len(views)==len(example):
 (p/'views.json').write_text(json.dumps(views,separators=(',',':')),'utf8')
 video()
