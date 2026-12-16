import cv2,numpy as np,json
from pathlib import Path
p=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text('utf8'))
q=p/'comparison'
keys=['v1','S02','S03']
data=[load(q/(k+'-video.json')) for k in keys]
index={**load(p.parent/'S02/sources.json'),**load(p/'sources.json')}
grid=[]
for source in load(q/'paired.json')['frames']:
 if not any(row[source]['request_times'] for row in data):continue
 tiles=[]
 for k,row in zip(keys,data):
  events=[v for v in row[source]['events'] if v['event']=='review_requested']
  img=np.zeros((228,400,3),np.uint8)
  label=k+' / '+source
  if events:
   first=events[0]
   n=round(first['time_s']*index[source]['fps'])
   cap=cv2.VideoCapture(index[source]['path'])
   for _ in range(n+1):assert cap.grab()
   ok,im=cap.retrieve()
   assert ok
   cap.release()
   h,w=im.shape[:2];m=min(400/w,228/h)
   w,h=round(w*m),round(h*m)
   x,y=(400-w)//2,(228-h)//2
   img[y:y+h,x:x+w]=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
   a,b,c,d=first['box_xyxy']
   cv2.rectangle(img,(x+int(w*a),y+int(h*b)),(x+int(w*c)-1,y+int(h*d)-1),(0,176,255),2)
   label+=' / %.2f s'%first['time_s']
  else:label+=' / no request'
  img=cv2.copyMakeBorder(img,32,0,0,0,cv2.BORDER_CONSTANT,value=(46,60,15))
  cv2.putText(img,label,(11,22),0,.55,(245,245,245),1,cv2.LINE_AA)
  tiles.append(img)
 grid.append(np.hstack(tiles))
cv2.imwrite(str(p/'requests.jpg'),np.vstack(grid),[cv2.IMWRITE_JPEG_QUALITY,94])
