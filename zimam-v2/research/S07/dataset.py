"""S07 manifest and annotations. Use a new data directory without touching S06."""
from seqscan import items,p
import csv,json,cv2,hashlib,numpy as np
from collections import Counter,defaultdict
root=p/'data'
prev=p.parent/'S06/data'
names=['smoke','fog','steam','dust','flame','cloud']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def select(g,n):return [g[j] for j in np.linspace(0,len(g)-1,min(n,len(g))).astype(int)]
rows=[];seen=set();images=[];labels=Counter()
def add(split,k,f,boxes,origin,frame='',variant='',tag=''):
 name=k+'_'+f.stem+variant
 dst=root/split/'images'/(name+'.jpg')
 lab=root/split/'labels'/(name+'.txt')
 assert not dst.exists(),name
 im=cv2.imread(str(f))
 if im.shape[1]>1152:im=cv2.resize(im,(1152,round(1152*im.shape[0]/im.shape[1])),interpolation=3)
 if origin=='S06':dst.write_bytes(f.read_bytes())
 else:assert cv2.imwrite(str(dst),im,[1,95])
 digest=sha(dst)
 assert digest not in seen,name
 seen.add(digest)
 sig=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(64,36),interpolation=3).ravel().astype('float32')
 sig-=sig.mean();images.append(sig/max(.001,np.linalg.norm(sig)))
 text=[];classes=[]
 for t,l,u,r,b in boxes:
  l,u,r,b=max(l,0),max(u,0),min(1,r),min(1,b)
  if r-l<.002 or b-u<.002:continue
  text.append(f'{t} {(l+r)/2:.7f} {(u+b)/2:.7f} {r-l:.7f} {b-u:.7f}\n')
  labels[split,names[t]]+=1;classes.append(names[t])
 lab.write_text(''.join(text),'ascii')
 rows.append(dict(split=split,source_id=k,name=name,sha256=digest,label_sha256=sha(lab),boxes=len(text),classes='+'.join(sorted(set(classes))),mixed=int(len(set(classes))>1),origin=origin,frame=frame,original=f.as_posix(),tag=tag))

def replay():
 for r in csv.DictReader((prev/'manifest.csv').open()):
  part,k,name=r['split'],r['source_id'],r['name']
  if part=='test':continue
  if k=='train10' and int(r['detail']):continue
  f=prev/part/'images'/(name+'.jpg');l=prev/part/'labels'/(name+'.txt')
  assert sha(f)==r['sha256'] and sha(l)==r['label_sha256']
  boxes=[]
  for line in l.read_text().splitlines():
   t,x,y,w,h=map(float,line.split());boxes.append([int(t),x-w/2,y-h/2,x+w/2,y+h/2])
  # Bands of visible weather clouds. Omit sky-only cases.
  if k=='uav-S1':boxes.append([5,0,0,1,.35])
  elif k=='uav-N1' and name.endswith(('01','19')):boxes.append([5,.09,0,1,.38])
  elif k=='M2' and name.endswith('_05'):boxes.append([5,0,0,1,.19])
  elif k in ('W01','W20','H09'):boxes.append([5,0,0,1,.50])
  elif k=='W05' and '_crop' not in name:boxes.append([5,.51,.09,1,.32])
  elif k=='W17' and '_crop' not in name:boxes.append([5,0,0,1,.33])
  elif k=='train15' and name.endswith('000656'):boxes.append([5,0,0,1,.24])
  elif k=='train04' and not int(r['detail']):boxes.append([5,0,0,1,.33])
  elif k=='train09':boxes.append([5,0,0,.45,.49])
  elif k=='train11' and name.endswith('001241'):boxes.append([5,.49,0,1,.42])
  add(part,k,f,boxes,'S06',tag='prior-'+r['detail'])
def fireman():
 for d in sorted((p/'seq').iterdir()):
  k=d.name
  # Exclude similar views of the previous low-intensity test fire and unused footage.
  if k not in ['train02','train03','train07','train08','train14','train15','train18','train09','val05','test04','train11','train13']:continue
  group=list(items(d))
  if k=='train15':group=[a for a in group if 51<=int(a[0].stem[-6:])<=356 or 975<=int(a[0].stem[-6:])<=998]
  if k=='train13':group=[a for a in group if int(a[0].stem[-6:])>=400 and a[2]]
  if k=='train11':group=[a for a in group if int(a[0].stem[-6:])<300]
  oldnames={a['original'].split('/')[-1] for a in csv.DictReader((prev/'manifest.csv').open()) if a['source_id']==k}
  group=[a for a in group if a[0].name not in oldnames]
  split='test' if k in ['val05','train14','test04'] else 'train'
  for f,level,boxes in select(group,{'train15':16,'train09':7,'train11':6,'train13':10,'val05':10,'train14':5,'test04':5}.get(k,5)):
   n=int(f.stem[-6:])
   if k=='train15':boxes.append([5,0,0,1,.35 if n<500 else .21])
   if k=='val05':boxes.append([5,0,0,.91,.19])
   if k=='train09':boxes.append([5,0,0,.41,.48])
   if k=='train11':boxes.append([5,.70,0,1,.42])
   add(split,k,f,boxes,'FireMan',n,tag=level or '')
def steam():
 # Interpolated on the same uninterrupted UAS shot, in pixel coordinates at 600x338.
 keys=[240,450,620,780,900]
 paths=[[[100,128,139,159],[97,137,129,165],[82,136,114,166],[47,158,88,195],[14,178,59,204]],
        [[410,65,461,96],[407,68,457,93],[409,58,459,82],[411,66,465,91],[418,67,479,97]],
        [[476,59,533,85],[476,54,533,78],[481,44,536,72],[488,48,544,75],[492,51,557,82]],
        [[546,40,600,72],[547,34,600,66],[549,28,600,56],[554,31,600,58],[568,34,600,65]],
        [[130,0,240,119],[115,0,232,120],[82,0,211,114],[80,0,203,131],[69,0,194,139]]]
 src=p/'media/U1.mp4';assert sha(src)==json.loads((p/'media/U1.json').read_text())['sha256']
 dst=p/'scan/U1';dst.mkdir(parents=True,exist_ok=True)
 v=cv2.VideoCapture(str(src)); count=0
 while v.grab():
  if count in range(240,901,30):
   ok,im=v.retrieve();assert ok
   f=dst/f'{count:04d}.jpg'
   im=cv2.resize(im,(1152,648),interpolation=3)
   cv2.imwrite(str(f),im,[1,96])
   b=[[2,*[np.interp(count,keys,axis)/scale for axis,scale in zip(zip(*path),[600,338,600,338])]] for path in paths]
   add('train','U1',f,b,'USGS',count,tag='mainly steam')
  count+=1
 v.release()
 assert count==4043,count
def run():
 root.mkdir()
 for part in ['train','valid','test']:
  for typ in ['images','labels']:(root/part/typ).mkdir(parents=True)
 replay();fireman();steam()
 with (root/'manifest.csv').open('x',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (root/'data.yaml').write_text(json.dumps(dict(path=root.resolve().as_posix(),train='train/images',val='valid/images',test='test/images',names=names,nc=len(names)),indent=2))
 print(len(rows),Counter(r['split'] for r in rows),labels)
 print('mixed',Counter((r['split'],r['source_id']) for r in rows if r['mixed']))
 X=np.stack(images);corr=X@X.T
 for i,r in enumerate(rows):
  if r['split']=='train':continue
  sim,j=max((corr[i,j],j) for j,t in enumerate(rows) if t['split']!=r['split'])
  if sim>.965:print('check',r['name'],round(sim,4),rows[j]['name'])
if __name__=='__main__':run()
