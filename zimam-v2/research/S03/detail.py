import cv2,numpy as np,sys
from pathlib import Path
p=Path(__file__).resolve().parent
alltiles=[]
for arg in sys.argv[1:]:
 tag,x,y=arg.split(',')
 x=int(x);y=int(y)
 tiles=[]
 for i in [42,46,50,55,60,66,72,78]:
  img=cv2.imread(str(p/'frames'/(tag+'_%03d.jpg'%i)))
  m=cv2.resize(img,(1440,800),interpolation=cv2.INTER_AREA)[y*2:y*2+180,x*2:x*2+340].copy()
  for u in range(0,340,40):
   cv2.putText(m,str(u//2+x),(u,10),0,.30,(0,255,255),1,cv2.LINE_AA)
   for v in range(20,180,20):m[v,u]=(0,255,255)
  for v in range(20,180,40):
   cv2.putText(m,str(v//2+y),(319,v),0,.30,(0,255,255),1,cv2.LINE_AA)
  cv2.putText(m,f'{tag}/{i}',(0,176),0,.45,(0,255,255),1,cv2.LINE_AA)
  tiles.append(m)
 alltiles.append(np.vstack(tiles))
cv2.imwrite(str(p/'detail.jpg'),np.hstack(alltiles),[cv2.IMWRITE_JPEG_QUALITY,96])
