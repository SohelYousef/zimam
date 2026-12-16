import sys
import cv2,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
def band(tag,ids):
 imgs=[]
 for i in ids:
  f=p/'frames'/(tag+'_%03d.jpg'%i)
  if not f.is_file():continue
  im=cv2.resize(cv2.imread(str(f)),(720,400),interpolation=cv2.INTER_AREA)
  for x in range(0,720,50):
   cv2.putText(im,str(x),(x,146),0,.34,(0,255,255),1,cv2.LINE_AA)
   for y in range(150,241,10):cv2.circle(im,(x,y),0,(0,255,255),-1)
  for y in range(160,241,20):
   cv2.putText(im,str(y),(690,y),0,.34,(0,255,255),1,cv2.LINE_AA)
  cv2.putText(im,f'{tag} / {i}',(5,250),0,.48,(0,255,255),1,cv2.LINE_AA)
  imgs.append(im[131:255])
 if imgs:return np.vstack(imgs)
if __name__=="__main__":
 tags=sys.argv[2:]
 imgs=[band(tag,[int(i) for i in sys.argv[1].split(',')]) for tag in tags]
 imgs=[im for im in imgs if im is not None]
 if len(imgs)%2:imgs.append(np.zeros_like(imgs[-1]))
 if imgs:cv2.imwrite(str(p/'bands.jpg'),np.vstack([np.hstack(imgs[k:k+2]) for k in range(0,len(imgs),2)]),[cv2.IMWRITE_JPEG_QUALITY,96])
