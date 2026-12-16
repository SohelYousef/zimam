from assess import *
import numpy as np,cv2
cv2.setNumThreads(2)
pics=[]
for k in ['G02','RAW3','NX3','S7']:
 d=compute(k,False)
 print(k)
 pair=[]
 for ver in ['S10','S11']:
  e=d['results'][ver][0];j=round(e['time_s']*d['fps'])
  truth=box(k,e['time_s'])
  print(ver,e['time_s'],e['box_xyxy'],iou(e['box_xyxy'],truth) if truth else '-')
  im=cv2.imread(str(old/'views'/f'{k}-{j}.jpg')); im=cv2.resize(im,(430,245))
  if truth:
   x,y,u,v=(np.array(truth)*[429,244,429,244]).astype(int)
   cv2.rectangle(im,(x,y),(u,v),(255,255,255),1)
  x,y,u,v=(np.array(e['box_xyxy'])*[429,244,429,244]).astype(int)
  cv2.rectangle(im,(x,y),(u,v),(50,206,255) if ver=='S10' else (100,247,90),2)
  strip=np.full((30,430,3),(44,48,22),np.uint8)
  cv2.putText(strip,f"{k}  /  {ver}  /  {e['time_s']:.2f} s",(12,20),0,.55,(244,244,240),1,cv2.LINE_AA)
  pair.append(np.vstack([im,strip]))
 pics.append(np.hstack(pair))
cv2.imwrite(str(p/'spot.jpg'),np.vstack(pics))
