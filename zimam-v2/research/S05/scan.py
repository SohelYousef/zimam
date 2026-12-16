from pathlib import Path
import json,cv2,sys
import numpy as np
p=Path(__file__).resolve().parent
cv2.setNumThreads(2)
def sample(k):
 d=json.loads((p/f'media/{k}.json').read_text('utf8'))
 cap=cv2.VideoCapture(d['path'])
 n=d['frames']
 folder=p/'scan'/k
 folder.mkdir(exist_ok=True,parents=True)
 selected=set(np.rint(np.linspace(.01,.98,60)*n).astype(int))
 tiles=[]
 idx=0
 while cap.grab():
  if idx in selected:
   ok,img=cap.retrieve()
   assert ok
   h,w=img.shape[:2]
   img=cv2.resize(img,(960,round(h*960/w)),interpolation=cv2.INTER_AREA)
   num=len(tiles)
   cv2.imwrite(str(folder/f'{num:02}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,96])
   tile=cv2.resize(img,(226,126),interpolation=cv2.INTER_AREA)
   cv2.putText(tile,f'{k} {num}',(4,18),0,.51,(0,0,0),3)
   cv2.putText(tile,f'{k} {num}',(4,18),0,.51,(40,245,255),1,cv2.LINE_AA)
   tiles.append(tile)
  idx+=1
 cap.release()
 print(k,idx,n,len(tiles),flush=True)
 (folder/'selected.json').write_text(json.dumps(sorted(int(i) for i in selected if i<idx)))
 for label,v in [('overview',tiles[::3]),('all',tiles)]:
  while len(v)%5:v.append(np.zeros_like(tiles[0]))
  cv2.imwrite(str(p/(k+'-'+label+'.jpg')),np.vstack([np.hstack(v[i:i+5]) for i in range(0,len(v),5)]))
if __name__=='__main__':
 for key in sys.argv[1:]:sample(key)
