from pathlib import Path
import cv2,numpy as np,torch,sys
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s09 import Inspector
from zimam_v2.sadeem_s08 import Fusion
from zimam_v2.core import Policy
p=Path('.local/sadeem/S12')
old=p.parent/'S08'
q=p/'predictions';q.mkdir(exist_ok=True)
cv2.setNumThreads(2)
fusion=Fusion(p.parent/'S11/backups/S08',Policy(),'cuda')
net=Inspector(p/'selected',fusion,'cuda')
def run(k):
 fn=q/(k+'.json')
 if fn.is_file():return
 src=read(old/'evidence'/(k+'.json')) if (old/'evidence'/(k+'.json')).exists() else read(p/'evidence'/(k+'.json'))
 assert sha(Path(src['path']))==src['sha256']
 cap=cv2.VideoCapture(src['path']);i=0
 recorded=[];buffer=[]
 def flush():
  pred=net.predict([x[1] for x in buffer])
  for (j,_),rows in zip(buffer,pred,strict=True):recorded.append(dict(frame=j,rows=rows))
  buffer.clear()
 while cap.grab():
  if i%src['stride']==0:
   ok,im=cap.retrieve()
   assert ok
   buffer.append((i,im))
   if len(buffer)==7:flush()
  i+=1
 if buffer:flush()
 cap.release()
 assert i==src['frames'] and [r['frame'] for r in recorded]==[s['frame'] for s in src['samples']]
 write(fn,dict(sha256=src['sha256'],samples=recorded))
 print(k,len(recorded),sum(len(r['rows']) for r in recorded),flush=True)
for k in sys.argv[1:]:run(k)
