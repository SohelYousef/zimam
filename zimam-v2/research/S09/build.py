"""DINO feature cache, train and validation sources only. No test features."""
from pathlib import Path
import csv,numpy as np,torch,cv2,sys
from zimam_v2.sadeem_compare import sha,write,read,reference
from zimam_v2.sadeem_patches import visual,encode
p=Path('.local/sadeem/S09')
old=p.parent/'S07'
sys.path.insert(0,str(p.parent/'S06'))
from inspect_sequences import items
cv2.setNumThreads(2)
cache=p/'learn'
cache.mkdir(exist_ok=True)
def prior():
 for r in csv.DictReader(open(old/'data/manifest.csv',encoding='utf8')):
  if r['split'] not in ['train','valid']:continue
  f=old/'data'/r['split']/'images'/(r['name']+'.jpg')
  label=f.parent.parent/'labels'/(f.stem+'.txt')
  assert sha(f)==r['sha256'] and sha(label)==r['label_sha256']
  labels=[[int(s.split()[0]),*b] for s,b in zip(label.read_text().splitlines(),reference(label),strict=True)]
  yield dict(path=f.as_posix(),sha256=sha(f),source=r['source_id'],split=r['split'],labels=labels)
def more():
 for k in ['train13','train04','train10','train09','val03']:
  d=p.parent/'S06/seq'/k
  a=[t for t in items(d) if any(b[0]==0 for b in t[2]) and (t[1]=='low' or k=='train09') and (k!='train04' or '0033' in t[0].stem)]
  for j in np.linspace(0,len(a)-1,min(14,len(a))).astype(int):
   f,level,b=a[j]
   yield dict(path=f.as_posix(),sha256=sha(f),source=k,split='valid' if k=='val03' else 'train',labels=b)
def run():
 seen=set();rows=[]
 for r in [*prior(),*more()]:
  if r['sha256'] not in seen:
   seen.add(r['sha256']);rows.append(r)
 sets=[set(r['source'] for r in rows if r['split']==split) for split in ('train','valid')]
 assert sets[0].isdisjoint(sets[1])
 if not (cache/'data.json').exists():write(cache/'data.json',rows)
 assert rows==read(cache/'data.json')
 net=visual(p/'backups/dino','cuda')
 print(len(rows),flush=True)
 for j in range(0,len(rows),8):
  f=cache/f'{j:04d}.npy'
  if f.exists():continue
  batch=rows[j:j+8]
  images=[cv2.imread(r['path']) for r in batch]
  # Flip is performed together with the labels during training.
  z=encode(net,images)
  x=torch.cat([torch.nn.functional.normalize(v,dim=1) for v in z],dim=1)
  np.save(f,x.half().cpu().numpy())
  if j%128==0:print(j,flush=True)
if __name__=='__main__':run()
