import cv2, numpy as np
from pathlib import Path
import sys
p=Path('.local/sadeem/S07')
sys.path.insert(0,str(p.parent/'S06'))
from inspect_sequences import items
def show():
 stack=[]
 for d in sorted((p/'seq').glob('*')):
  group=list(items(d))
  if not group:continue
  print(d.name,len(group),group[0][1],len(group[0][2]))
  cells=[]
  for i in [0,len(group)//2,-1]:
   f,_,labels=group[i]
   im=cv2.resize(cv2.imread(str(f)),(278,156),interpolation=3)
   for t,x,y,r,u in labels:cv2.rectangle(im,(round(x*278),round(y*156)),(round(r*278),round(u*156)),(0,255,200) if not t else (0,5,255),1)
   name=d.name+' '+f.stem[-4:]
   cv2.putText(im,name,(2,146),0,.45,(0,0,0),3)
   cv2.putText(im,name,(2,146),0,.45,(170,255,240),1)
   cells.append(im)
  stack.append(np.hstack(cells))
 cv2.imwrite(str(p/'sequences.jpg'),np.vstack(stack))
if __name__=='__main__':show()
