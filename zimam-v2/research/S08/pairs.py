"""Extract supervised temporal pairs from earlier splits, excluding evaluation clips."""
from pathlib import Path
import sys,cv2,numpy as np,json,csv
from zimam_v2.sadeem_compare import read,sha,write
from zimam_v2.sadeem_motion import Motion,crop
from zimam_v2.sadeem_s08 import motion_vector,spatial
from zimam_v2.sadeem_patches import visual
p=Path('.local/sadeem/S08')
base=p.parent
s7=base/'S07'
s6=base/'S06'
sys.path.insert(0,str(s6))
from inspect_sequences import items
from marks import marks,other
cv2.setNumThreads(2)
net=visual(p/'backups/dino','cuda')
root=p/'pairs'
root.mkdir(exist_ok=True)
def yolo(path,cls):
 for row in path.read_text().splitlines():
  t,x,y,w,h=map(float,row.split())
  if t==cls:yield np.clip([x-w/2,y-h/2,x+w/2,y+h/2],0,1).tolist()

def video(k,source,labels,cut=(0,0,1,1)):
 path=Path(source['path'])
 assert sha(path)==source['sha256']
 v=cv2.VideoCapture(str(path))
 step=round(v.get(5)/3)
 want={i-step for i in labels}|set(labels)
 mem={}
 n=0
 while n<=max(want) and v.grab():
  if n in want:
   ok,fr=v.retrieve()
   assert ok
   mem[n]=crop(fr,cut)[0].copy()
   if n in labels:
    assert n-step in mem
    boxes=[]
    for l,t,r,b in labels[n]:
     x,y,u,w=cut
     box=np.clip([(l-x)/(u-x),(t-y)/(w-y),(r-x)/(u-x),(b-y)/(w-y)],0,1).tolist()
     if box[0]<box[2] and box[1]<box[3]:boxes.append(box)
    if boxes:yield n-step,n,mem[n-step],mem[n],boxes,'video'
    del mem[n-step]
    if n+step not in labels:del mem[n]
  n+=1
 v.release()
 assert n>max(want)

def fireman(k):
 d=(s7 if k in ('train09','train11','train13','train15','train14','test04') else s6)/'seq'/k
 a={int(f.stem[-6:]):(f,level,[box[1:] for box in boxes if box[0]==0]) for f,level,boxes in items(d)}
 pairs=[]
 for i,(f,level,boxes) in a.items():
  if k=='train04' and not 3300<=i<3400:continue
  if k=='train13' and i<400:continue
  if k=='train15' and not (51<=i<=356 or 975<=i<=998):continue
  if not boxes:continue
  earlier=next((i-j for j in (3,2,1,4,5,6) if i-j in a),None)
  if earlier is not None:pairs.append((earlier,i))
 for j in np.linspace(0,len(pairs)-1,min(24,len(pairs))).astype(int):
  first,i=pairs[j]
  f,level,boxes=a[i]
  yield first,i,cv2.imread(str(a[first][0])),cv2.imread(str(f)),boxes[:2],level

def extract(k,part,target,pairs):
 out=root/(k+'.json')
 if out.exists():return
 rows=[]; feats=[]
 for first,n,prev,cur,boxes,intensity in pairs:
  motion=Motion()
  motion.update(prev,0)
  motion.update(cur,1/3)
  z=spatial(net,cur,boxes)
  for b,vec in zip(boxes,z,strict=True):
   rows.append(dict(source=k,part=part,label=target,previous=first,frame=n,intensity=intensity,box=b,quality=motion.quality,motion=motion_vector(motion,tuple(b))))
   feats.append(vec)
 print(k,part,target,len(rows),sum(t['motion'] is not None for t in rows),flush=True)
 if rows:
  np.save(root/(k+'.npy'),np.stack(feats))
  write(out,rows)

def main():
 for k in ['train04','train10','train09','train11','train13','train15','val03','test05','test02','test03','train14','test04']:
  extract(k,'train' if k.startswith('train') and k!='train14' else 'valid' if k=='val03' else 'test','smoke',fireman(k))
 for k in ['U1','S1','T4','T5','T7','F1','M5','D1','D2','M1','V01','V02','F3','D3']:
  fold=s7 if k=='U1' else s6 if k.startswith('M') else base/'S04' if k.startswith('V') else base/'S05'
  src=read(fold/('frames' if k.startswith('V') else 'media')/(k+'.json'))
  if k=='U1':
   labels={n:list(yolo(s7/'data/train/labels'/f'U1_{n:04d}.txt',2)) for n in range(240,901,30)}
  elif k.startswith('V'):
   labels={int(name[-4:]):[[x/100 for x in val[1:]]] for name,val in other.items() if name.startswith(k)}
  else:
   sel=read(fold/'scan'/k/'selected.json')
   if k=='S1':
    labels={sel[int(f.stem[-2:])]:list(yolo(f,0)) for f in (fold/'data/train/labels').glob('uav_S1_??.txt')}
   else:labels={sel[n]:[[v/100 for v in box]] for n,*box in marks[k]}
  cut=(.35,0,1,.94) if k=='T4' else (0,0,1,.91) if k=='T5' else (0,0,1,1)
  extract(k,'valid' if k in ('M1','V01','V02') else 'test' if k in ('F3','D3') else 'train','steam' if k[0] in 'TUV' else 'smoke' if k=='S1' else 'obscurant',video(k,src,labels,cut))
if __name__=='__main__':main()
