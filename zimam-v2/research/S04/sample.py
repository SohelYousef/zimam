"""Index actual frame numbers and materialize selected frames for visual annotation."""
from pathlib import Path
import cv2,numpy as np,sys,re,json,hashlib
p=Path(__file__).resolve().parent
frames=p/'frames'
frames.mkdir(exist_ok=True)
def sample(s):
 a=json.loads(s.read_text())
 k=a['id']
 if k=='M01':return
 path=s.with_suffix('.jpg' if k.startswith('P') else '.mp4')
 if (frames/(k+'.json')).exists():return
 with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']
 def save(i,img):
  assert img is not None
  h,w=img.shape[:2]
  if w>1536:img=cv2.resize(img,(1536,round(1536*h/w)),interpolation=cv2.INTER_AREA)
  assert cv2.imwrite(str(frames/(k+'_%04d.jpg'%i)),img,[cv2.IMWRITE_JPEG_QUALITY,96])
 if k.startswith('P'):
  save(0,cv2.imread(str(path)));fps=0;n=1;idx=[0]
 else:
  c=cv2.VideoCapture(str(path));n=int(c.get(7));fps=c.get(5);assert n>0
  if k.startswith('H'):
   page=(p/'research'/(a['event']+'.html')).read_text()
   series=re.findall(r'>(\d+)_([-+]\d+).jpg<',page)
   if len(series)!=n:print('count mismatch',k,n,len(series));return
   j=min(range(len(series)),key=lambda i:abs(int(series[i][1])))
   if abs(int(series[j][1]))>120:print('no near start',k);return
   a.update(start=j,offset=[int(t[1]) for t in series],timestamp=[int(t[0]) for t in series])
   idx=sorted(set(min(n-1,j+m) for m in [-27,-9,1,3,5,7,10,13,16,20,25,31,37] if j+m>=0))
  else:
   idx=[int((i+.5)*n/16) for i in range(16)]
  i=0
  while c.grab():
   if i in idx:save(i,c.retrieve()[1])
   i+=1
  c.release()
  assert i==n,(i,n)
 print(k,n,round(fps,2),idx,flush=True)
 a.update(path=path.relative_to(Path.cwd()).as_posix(),fps=fps,frames=n,samples=idx)
 (frames/(k+'.json')).write_text(json.dumps(a,indent=2))
def grid(names,width,height,cols):
 tiles=[]
 for k in names:
  files=sorted(frames.glob(k+'_*.jpg'))
  if k.startswith('H') and cols==4 and len(files)>=10:files=[files[i] for i in [1,4,8,-1]]
  for f in files:
   img=cv2.resize(cv2.imread(str(f)),(width,height),interpolation=cv2.INTER_AREA)
   cv2.putText(img,f.stem,(3,height-6),0,.5,(0,0,0),3,cv2.LINE_AA);cv2.putText(img,f.stem,(3,height-6),0,.5,(0,255,255),1,cv2.LINE_AA)
   tiles.append(img)
 if not tiles:raise ValueError(names)
 while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite(str(p/'grid.jpg'),np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))
if __name__=='__main__':
 if len(sys.argv)>1:grid(sys.argv[2:],300,166,int(sys.argv[1]))
 else:
  for s in sorted((p/'media').glob('*.json')):sample(s)
