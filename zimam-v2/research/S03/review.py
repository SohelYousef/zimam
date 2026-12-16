import cv2, numpy as np,sys
from pathlib import Path
p=Path(__file__).resolve().parent
imgs=[]
for tag in sys.argv[1:]:
 fs=sorted((p/'frames').glob(tag+'_*.jpg'),key=lambda k:int(k.stem.split('_')[-1]))
 if not fs:continue
 for f in fs:
  im=cv2.resize(cv2.imread(str(f)),(360,200),interpolation=cv2.INTER_AREA)
  for i in range(0,360,40):
   for j in range(0,200,20):im[j,i]=(0,245,255)
   cv2.putText(im,str(i),(i,10),0,.29,(0,255,255),1,cv2.LINE_AA)
  for j in range(40,200,40):cv2.putText(im,str(j),(339,j),0,.29,(0,255,255),1,cv2.LINE_AA)
  cv2.putText(im,f.stem,(4,195),0,.41,(0,255,255),1,cv2.LINE_AA)
  imgs.append(im)
cols=int(sys.argv[0]=='') or 4
while len(imgs)%cols:imgs.append(np.zeros_like(imgs[0]))
cv2.imwrite(str(p/'review.jpg'),np.vstack([np.hstack(imgs[i:i+cols]) for i in range(0,len(imgs),cols)]),[cv2.IMWRITE_JPEG_QUALITY,94])
