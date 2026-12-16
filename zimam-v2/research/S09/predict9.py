from pathlib import Path
import cv2,numpy as np,torch,sys
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s09 import Inspector
from zimam_v2.sadeem_s08 import Fusion
from zimam_v2.core import Policy
p=Path('.local/sadeem/S09')
old=p.parent/'S08'
q=p/'predictions';q.mkdir(exist_ok=True)
cv2.setNumThreads(2)
fusion=Fusion(p/'backups/S08',Policy(),'cuda')
net=Inspector(p/'head',fusion,'cuda')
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
if len(sys.argv)==1:
 rows=read(p/'learn/data.json');val=[]
 for j in range(0,len(rows),8):
  x=torch.from_numpy(np.load(p/'learn'/f'{j:04d}.npy')).float().cuda()
  group=[(i,r) for i,r in enumerate(rows[j:j+8]) if r['split']=='valid']
  if group:
   outputs=net.from_levels(x[[i for i,_ in group]].split(384,1))
   val.extend([dict(**r,rows=rr) for (i,r),rr in zip(group,outputs,strict=True)])
 if not (q/'valid.json').exists():write(q/'valid.json',val)
 print('valid',len(val),flush=True)
 for k in read(old/'comparison/final.json')['clips']:run(k)
else:
 for k in sys.argv[1:]:run(k)
