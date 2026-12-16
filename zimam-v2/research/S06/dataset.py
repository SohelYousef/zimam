"""Rebuild S06 in a new data directory only. Original footage is read-only."""
from pathlib import Path
import numpy as np,cv2,csv,json,hashlib,collections
from marks import marks,other
from inspect_sequences import items
p=Path('.local/sadeem/S06')
root=p/'data'
base=p.parent/'S05/data'
web=p.parent/'S04/comparison/web/test'
names=['smoke','fog','steam','dust','flame']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sample(arr,n):return [arr[j] for j in np.linspace(0,len(arr)-1,min(n,len(arr))).astype(int)]
def original(f):
 out=[]
 for l in (f.parent.parent/'labels'/(f.stem+'.txt')).read_text().splitlines():
  c,x,y,w,h=map(float,l.split())
  out.append([0,x-w/2,y-h/2,x+w/2,y+h/2])
 return out
rows=[]; signatures=[];stats=collections.Counter()
def add(split,k,f,boxes,origin='manual',light=False,clip=(0,0,1,1),detail=False):
 im=cv2.imread(str(f))
 assert im is not None,f
 h,w=im.shape[:2]; a,b,c,d=clip
 x1,y1,x2,y2=round(w*a),round(h*b),round(w*c),round(h*d)
 im=im[y1:y2,x1:x2]
 adj=[]
 for t,x,y,r,u in boxes:
  x,y,r,u=max(0,(x-a)/(c-a)),max(0,(y-b)/(d-b)),min(1,(r-a)/(c-a)),min(1,(u-b)/(d-b))
  if r-x>=.002 and u-y>=.002:adj.append([t,x,y,r,u])
 if boxes and not adj:return
 if im.shape[1]>1152:im=cv2.resize(im,(1152,round(1152*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA)
 name=k+'_'+f.stem+('_zoom' if detail else '')
 m=root/split/'images'/(name+'.jpg')
 l=root/split/'labels'/(name+'.txt')
 assert not m.exists(),m
 assert cv2.imwrite(str(m),im,[1,95])
 lines=[]
 for t,x,y,r,u in adj:
  stats[split,names[t]]+=1
  lines.append(f'{t} {(x+r)/2:.7f} {(y+u)/2:.7f} {r-x:.7f} {u-y:.7f}\n')
 l.write_text(''.join(lines))
 rows.append(dict(split=split,source_id=k,name=name,sha256=sha(m),label_sha256=sha(l),original=f.as_posix(),origin=origin,boxes=len(adj),light=int(light),detail=int(detail)))
 signatures.append(sig(im))
 if not detail and split=='train' and adj and len(adj)==1 and clip==(0,0,1,1) and (k in ('D2','D1','F1','M5','T7','train13','train04','train05','train10')):
  _,x,y,r,u=adj[0]
  if k in ('F1','M5'):
   a=.1 if len(rows)%3 else .36
   add(split,k,f,boxes,origin,light,(a,.08,a+.59,.97),True)
  elif (r-x)*(u-y)<.28:
   side=min(.9,max(.36,1.6*max(r-x,u-y)))
   a=max(0,min(1-side,(x+r-side)/2));b=max(0,min(1-side,(y+u-side)/2))
   add(split,k,f,boxes,origin,light,(a,b,a+side,b+side),True)
def sig(im):
 v=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(64,36),interpolation=3).astype('float32').ravel()
 v-=v.mean()
 return v/max(.01,np.linalg.norm(v))
def run():
 root.mkdir()
 for part in ['train','valid','test']:
  for typ in ['images','labels']:(root/part/typ).mkdir(parents=True)
 for d in sorted((p/'seq').iterdir()):
  if d.name in ('val02','train17'):continue  # prior landscape / reserved late sample
  part='train' if d.name.startswith('train') else 'valid' if d.name.startswith('val') else 'test'
  group=[a for a in items(d) if any(t[0]==0 for t in a[2])]
  if d.name=='train04':group=[a for a in group if '0033' in a[0].stem]
  picked=sample([a for a in group if a[1]=='low'],{'train':20,'valid':6,'test':12}[part])
  picked+=sample([a for a in group if a[1]!='low'],{'train':8,'valid':4,'test':7}[part])
  for f,level,boxes in picked:add(part,d.name,f,boxes,'FireMan-CVAT',level=='low')
 for k,ann in marks.items():
  part='test' if k in ['F3','D3'] else 'valid' if k=='M1' else 'train'
  folder=(p if k[0]=='M' else p.parent/'S05')/'scan'/k
  t={'D':3,'F':1,'T':2,'M':1}[k[0]]
  clip=(.35,0,1,.94) if k=='T4' else (0,0,1,.91) if k=='T5' else (0,0,1,1)
  for n,*coords in ann:
   add(part,k,folder/f'{n:02}.jpg',[[t,*[i/100 for i in coords]]] if coords else [],clip=clip)
 for name,(t,*coords) in other.items():
  k=name.split('_')[0]
  part='test' if k in ('G03','P03','P06','Z01','Z02','Z03') else 'valid' if k in ('V02','V01','P02','P11','P14') else 'train'
  if k.startswith('Z'):f=Path(read(p/'media'/(k+'.json'))['path'])
  else:f=(web if k=='G03' else base/('test' if part=='test' else 'train'))/'images'/(name+'.jpg')
  add(part,k,f,[[t,*[v/100 for v in coords[j:j+4]]] for j in range(0,len(coords),4)])
 for f in sorted((web/'images').glob('G02*')):add('test','G02',f,original(f),'prior smoke')
 allrows=list(csv.DictReader((base/'manifest.csv').open()))
 old=[r for r in allrows if r['split']=='train' and 'old' in r['source_id'] and int(r['boxes'])]
 for i in [5,18,40,41,0,1,2,3,4,8,9,11,13,14,15,16,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,38,42]:
  r=old[i];f=base/'train/images'/(r['name']+'.jpg')
  boxes=original(f)
  if i in [5,18,40,41]:
   for b in boxes:b[0]=4
  add('train',r['source_id'],f,boxes,'reviewed legacy')
 for k in sorted(set(a['source_id'] for a in allrows)):
  g=[r for r in allrows if r['source_id']==k and r['split']!='test' and r['transform']!='contrast']
  if not g:continue
  if k.startswith(('W','H')):selected=sample([r for r in g if int(r['boxes'])],7)+sample([r for r in g if not int(r['boxes'])],1)
  elif k in ('B01','s02-C1','uav-N1','uav-S1','B04'):selected=sample(g,8 if k=='uav-S1' else 4)
  else:continue
  for r in selected:
   f=base/r['split']/'images'/(r['name']+'.jpg')
   add(r['split'],k,f,original(f),'prior')
 with (root/'manifest.csv').open('x',newline='',encoding='utf8') as out:
  w=csv.DictWriter(out,list(rows[0]));w.writeheader();w.writerows(rows)
 (root/'data.yaml').write_text(json.dumps(dict(path=root.resolve().as_posix(),train='train/images',val='valid/images',test='test/images',names=names,nc=len(names)),indent=2))
 print(len(rows),collections.Counter(r['split'] for r in rows),stats)
 print(collections.Counter(r['source_id'] for r in rows if r['origin']=='FireMan-CVAT'))
 g=[r for r in allrows if r['source_id'].startswith('D0') and r['split']=='train']
 all_sigs=np.stack(signatures+[sig(cv2.imread(str(base/'train/images'/(r['name']+'.jpg')))) for r in g])
 pairs=all_sigs@all_sigs.T
 for i,r in enumerate(rows):
  if r['split']=='train':continue
  sim,j=max((pairs[i,j],j) for j,t in enumerate(rows+g) if t['split']!=r['split'])
  if sim>.965:print('inspect',round(sim,4),r['name'],(rows+g)[j]['name'])
if __name__=='__main__':run()
