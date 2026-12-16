"""Sample-aligned, local-only side by side visual review."""
from assess import *
import subprocess,cv2,numpy as np
cv2.setNumThreads(2)
oldviews=read(old/'views.json')
data=read(p/'final.json')
views={}
order=['PALE12','SIDE12','ENTRY12','CLEAN12','WISP11','TURN11','YARD11','PASS11','RAW2','NX2','EDGE2','FIR12','FAR12','MOVE12','PINE12','CROWN12','CUT12','G02','T1','WA8']
(p/'views').mkdir(exist_ok=True)
for k in order:
 log=read(p/'release'/(k+'.json'))
 rows=[]
 if k in fresh:cap=cv2.VideoCapture(log['path'])
 for j,s in enumerate(log['samples']):
  t=round(s['frame']/log['fps'],4)
  if k in fresh:
   ok,pic=cap.read();assert ok
   img=f'views/{k}-{j}.jpg'
   if not (p/img).is_file():assert cv2.imwrite(str(p/img),pic,[1,92])
  else:
   v=oldviews[k][j]
   assert v['t']==t
   img='../S11/'+v['im'] if not v['im'].startswith('../') else v['im']
   assert (p/img).is_file()
  rows.append(dict(t=t,im=img,truth=s['truth'],**{v:[dict(box=z['box_xyxy'],id=z['track_id'],confirmed=z['confirmed']) for z in s[v]]for v in ['S11','S12']}))
 views[k]=rows
 if k in fresh:cap.release()
(p/'views.json').write_text(json.dumps(views,separators=(',',':')),'utf8')
movie=p/'S12-comparison.mp4'
def make():
 proc=subprocess.Popen(['ffmpeg','-n','-loglevel','error','-f','rawvideo','-s','1536x576','-r','3','-pix_fmt','bgr24','-i','-','-vf','fps=24','-an','-pix_fmt','yuv420p','-preset','veryfast','-threads','2','-crf','18','-c:v','libx264',str(movie)],stdin=subprocess.PIPE)
 n=0
 for k in ['PALE12','SIDE12','ENTRY12','WISP11','RAW2']:
  c=data['clips'][k]
  for j,z in enumerate(views[k]):
   im=cv2.imread(str(p/z['im']))
   bg=np.full((576,1536,3),(46,38,10),np.uint8)
   def label(s,x,y,size=.6,color=(235,242,242),w=1):
    cv2.putText(bg,s,(x,y),0,size,color,w,cv2.LINE_AA)
   title={'PALE12':'Pale smoke','SIDE12':'Off-centre plume','ENTRY12':'Horizon entry','WISP11':'Thin smoke over yard','RAW2':'Camera turn'}[k]
   attribution='Pesonen et al. / Boreal Forest Fire  |  CC BY 4.0  |  Sparse frames, nominal 1 sample/s' if k in fresh else ('Jared Eglinski / Edmonton  |  CC BY 3.0' if k=='WISP11' else 'Wang et al. / IGNITE  |  CC BY 4.0')
   for a,v in enumerate(['S11','S12']):
    start=768*a
    pic=cv2.resize(im,(768,432),interpolation=cv2.INTER_AREA)
    label(v+'   /   '+('PARENT' if not a else 'LIGHT SMOKE'),start+20,34,.76,(177,242,190),2)
    label(k+'   /   '+title,start+20,60)
    stamp='Frame '+str(c['index'][j]) if k in fresh else f"{z['t']:.2f} s"
    label(stamp,start+620,35)
    def coords(box):return np.rint(np.multiply(box,[767,431,767,431])).astype(int).tolist()
    if z['truth']:
     l,t,r,b=coords(z['truth'])
     for x in range(l,r,13):
      for y in (t,b):cv2.line(pic,(x,y),(min(r,x+6),y),(255,255,255),1)
     for y in range(t,b,13):
      for x in (l,r):cv2.line(pic,(x,y),(x,min(b,y+6)),(255,255,255),1)
    for box in z[v]:
     x,y,u,b=coords(box['box']);color=(114,247,118) if box['confirmed']else (48,187,255)
     cv2.rectangle(pic,(x,y),(u,b),color,2)
     x=min(699,x);y=max(23,y)
     cv2.rectangle(pic,(x,y-22),(x+65,y),color,-1)
     cv2.putText(pic,'#'+str(box['id']),(x+3,y-5),0,.53,(22,35,23),1,cv2.LINE_AA)
    bg[72:504,start:start+768]=pic
   cv2.line(bg,(767,0),(767,504),(20,21,19),2)
   label('White dashed = reference     /     Amber = candidate     /     Green = repeated observation     /     L = additional tracker',20,534,.62)
   label(attribution+'  |  Resized and annotated  |  Human review only',20,561,.54,(183,222,199))
   if k=='PALE12' and j==8:cv2.imwrite(str(p/'preview.jpg'),bg)
   for _ in range(3 if k in fresh else 1):
    proc.stdin.write(bg.tobytes());n+=1
 proc.stdin.close();assert proc.wait()==0
 cap=cv2.VideoCapture(str(movie))
 assert cap.get(7)==n*8 and cap.get(5)==24 and cap.read()[0]
 cap.release()
 print(len(views),n/3,'seconds',movie.stat().st_size)
if not movie.exists():make()
