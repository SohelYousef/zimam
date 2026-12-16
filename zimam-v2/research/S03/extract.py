import cv2, json, re, sys, os
from pathlib import Path
import numpy as np
from zimam_v2.sadeem_data import sha
p=Path(__file__).resolve().parent
med=p/'media'
frames=p/'frames'
frames.mkdir(exist_ok=True)
def dump(tag,i,im):
 h,w=im.shape[:2]
 if w>1536:im=cv2.resize(im,(1536,round(1536*h/w)),interpolation=cv2.INTER_AREA)
 file=frames/(tag+'_%03d.jpg'%i)
 if not file.exists():assert cv2.imwrite(str(file),im,[cv2.IMWRITE_JPEG_QUALITY,95])
def extract(tag):
 index=json.loads((med/(tag+'.json')).read_bytes())
 if tag.startswith('D'):
  files=sorted((med/tag).glob('*.jpg'),key=lambda f:int(re.search(r'(\d+)\.jpg',f.name)[1]))
  assert len(files)==len(index['files']) and {sha(f) for f in files}==set(index['files'].values())
  # Keep sampling order explicit for the time-coded DJI files.
  if tag=='D008': files.sort(key=lambda f:int(f.stem.split('_')[-2]))
  for i,f in enumerate(files):
   if i%3==0 or i==len(files)-1:dump(tag,i,cv2.imread(str(f)))
  return
 file=next(f for f in med.glob(tag+'.*') if f.suffix in ['.mp4','.avi','.webm'])
 assert sha(file)==(index['sha256'] if 'sha256' in index else next(iter(index['files'].values())))
 cap=cv2.VideoCapture(str(file));n=round(cap.get(7));fps=cap.get(5)
 if tag.startswith('W'):
  ids={10,30,42,46,50,55,60,66,72,78}
 else: ids={int((k+.5)*n/6) for k in range(6)}
 i=0
 while cap.grab():
  if i in ids:
   ok,im=cap.retrieve()
   assert ok
   dump(tag,i,im)
  i+=1
 cap.release()
 print(tag,n,i,round(fps,1))
 assert i>0
 (frames/(tag+'.json')).write_text(json.dumps(dict(path=file.relative_to(Path.cwd()).as_posix(),fps=fps,frames=i,sha256=sha(file))))
def grid(tags,cols,width=360,height=200):
 rows=[]
 for tag in tags:
  paths=sorted(frames.glob(tag+'_*.jpg'))
  if len(paths)<cols:continue
  tiles=[]
  for j in np.linspace(0,len(paths)-1,cols,dtype=int):
   path=paths[j]
   im=cv2.resize(cv2.imread(str(path)),(width,height),interpolation=cv2.INTER_AREA)
   bar=np.zeros((20,width,3),np.uint8)
   cv2.putText(bar,path.stem,(5,14),0,.5,(255,255,255),1,cv2.LINE_AA)
   for x in range(50,width,50):cv2.line(bar,(x,16),(x,19),(255,255,255))
   tiles.append(np.vstack((bar,im)))
  rows.append(np.hstack(tiles))
 if rows:cv2.imwrite(str(p/(tags[0]+'_view.jpg')),np.vstack(rows))
if __name__=='__main__':
 tags=[f.stem for f in sorted(med.glob('*.json'))]
 if len(sys.argv)==1:
  for tag in tags:
   if not any(frames.glob(tag+'_*.jpg')):extract(tag)
 else:
  grid(sys.argv[2:],int(sys.argv[1]))
