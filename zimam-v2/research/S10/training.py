"""Keyframe annotations for the 5 S09 RGB excerpts. Sample index, normalized XYXY in percent."""
from pathlib import Path
import numpy as np,cv2,torch
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_patches import visual,encode
from zimam_v2.sadeem_s09 import features
p=Path('.local/sadeem/S10')
old=p.parent/'S09'
# Approximate extent of visible wisps. Interpolation only within short continuous shots.
marks={
 'AZ1':[[[0,79,3,100,50],[7,80,2,100,52],[13,79,0,100,50],[20,76,0,100,49]]],
 'AZ2':[[[0,0,27,52,100],[7,0,36,52,100],[14,0,51,49,100],[20,0,58,47,100]],
        [[0,65,36,100,58],[9,60,38,100,64],[20,58,49,100,74]]],
 'AZ3':[[[0,0,34,48,100],[8,0,43,46,100],[15,0,9,49,100],[23,0,0,44,100]]],
 'IG1':[[[0,0,0,44,100],[10,0,0,38,100],[19,0,0,51,100],[29,0,0,55,100]],
        [[0,42,9,89,90],[9,41,2,89,95],[19,51,1,95,90],[29,52,0,90,58]]],
 'IG4':[[[10,0,0,60,50],[11,0,0,65,54],[12,0,0,64,69],[13,0,0,58,58],[14,13,0,68,55],[15,15,0,71,50],
         [16,17,0,60,46],[17,30,0,50,15],[18,34,0,52,23],[19,23,0,57,38],[20,7,0,73,66],[21,0,0,78,83],[22,0,0,92,100],[23,0,0,88,100],[24,0,0,82,100]]]
}
def boxes(key,j):
 result=[]
 for path in marks[key]:
  if path[0][0]<=j<=path[-1][0]:
   t,*lines=zip(*path)
   result.append([0,*[float(np.interp(j,t,line)/100) for line in lines]])
 return result
if __name__=='__main__':
 cv2.setNumThreads(2)
 net=visual(p/'backups/S09/dino','cuda')
 folder=p/'train';folder.mkdir(exist_ok=True)
 rows=[];xx=[];ids={}
 for k in marks:
  src=read(old/'media'/(k+'.json'))
  v=Path(src['path']);assert sha(v)==src['sha256']
  ids[k]=src['sha256']
  cap=cv2.VideoCapture(str(v))
  step=max(1,round(src['fps']/3))
  n=0;batch=[]
  def flush():
   if batch:xx.append(features(encode(net,batch)).cpu().half().numpy());batch.clear()
  while cap.grab():
   if n%step==0:
    ok,image=cap.retrieve();assert ok
    batch.append(image)
    rows.append(dict(source=k,path=src['path'],frame=n,labels=boxes(k,n//step),split='train',sha256=ids[k]))
    if len(batch)==6:flush()
   n+=1
  flush()
  cap.release();assert n==src['frames']
  print(k,len(rows),flush=True)
 assert len(rows)==121
 allx=np.concatenate(xx);assert len(allx)==len(rows)
 np.save(folder/'new.npy',allx)
 write(folder/'labels.json',rows)
 write(folder/'manifest.json',dict(sources=ids,features=sha(folder/'new.npy'),labels=sha(folder/'labels.json'),previous=sha(old/'learn/data.json')))
 print('frames, positives, regions',len(rows),sum(bool(r['labels']) for r in rows),sum(len(r['labels']) for r in rows))
