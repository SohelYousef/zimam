import cv2,numpy as np,sys
from pathlib import Path
p=Path(__file__).resolve().parent
alltiles=[]
for arg in sys.argv[1:]:
 tag,x,y=arg.split(',')
 x=int(x);y=int(y)
 tiles=[]
 for path in sorted((p/'frames').glob(tag+'_*.jpg'))[2:]:
  img=cv2.imread(str(path))
  m=cv2.resize(img,(1080,600),interpolation=cv2.INTER_AREA)[int(y*1.5):int(y*1.5)+150,int(x*1.5):int(x*1.5)+330].copy()
  for u in range(0,330,30):
   cv2.putText(m,str(int(u/1.5)+x),(u,10),0,.29,(0,240,255),1,cv2.LINE_AA)
   for v in range(15,150,15):m[v,u]=(0,255,255)
  for v in range(30,150,30):
   cv2.putText(m,str(int(v/1.5)+y),(307,v),0,.3,(0,255,255),1,cv2.LINE_AA)
  cv2.putText(m,path.stem,(0,145),0,.4,(0,255,255),1,cv2.LINE_AA)
  tiles.append(m)
 alltiles.append(np.vstack(tiles))
cv2.imwrite(str(p/'detail.jpg'),np.hstack(alltiles),[cv2.IMWRITE_JPEG_QUALITY,95])
