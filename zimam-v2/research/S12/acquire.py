import json,requests,cv2,io,sys,hashlib,time,threading,urllib.parse,concurrent.futures as cf,zipfile
from pathlib import Path
import numpy as np
from catalog import p
from catalog import q
from collections import defaultdict
groups=defaultdict(list)
records={r['filename']:r for f in q.glob('[0-9]*.json') for r in json.loads(f.read_bytes())['results'] if 'Subset-A/' in r['pathname'] and 'evo' not in r['filename'].lower()}
for f in records:
 if '_frame' in f and f.endswith('.jpg'):groups[f.split('_frame')[0]].append(int(f.split('_frame')[1].split('.')[0]))

base='https://www.kaggle.com/api/v1/datasets/download/mujtabaahmed000002/boreal-forest-fire-subset-a'
out=p/'frames';out.mkdir(exist_ok=True)
def source(k):
 return records[k]['pathname'].lstrip('/')
def convert(k,b):
 assert records[k]['checksum']=='sha256:'+hashlib.sha256(b).hexdigest(),k
 if k.endswith('jpg'):
  im=cv2.imdecode(np.frombuffer(b,dtype=np.uint8),1)
  assert im.shape[:2] in [(2160,3840),(2160,4096)],im.shape
  im=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
  b=cv2.imencode('.jpg',im,[1,96])[1].tobytes()
 (out/k).write_bytes(b)
def grab(k):
 if (out/k).is_file():return True
 if records[k]['size']==0:convert(k,b'');return True
 if (q/k).exists():convert(k,(q/k).read_bytes());return True
 for i in range(2):
  try:
   with requests.get(base+'/'+urllib.parse.quote(source(k),safe=''),timeout=55)as resp:
    if resp.status_code==429:
     print('throttled',k,flush=True);return False
    if resp.status_code!=200:raise ValueError(resp.status_code)
    b=resp.content
    if b.startswith(b'PK'):b=zipfile.ZipFile(io.BytesIO(b)).read(zipfile.ZipFile(io.BytesIO(b)).namelist()[0])
    convert(k,b);return True
  except Exception as e:
   print(k,type(e).__name__,str(e)[:70],flush=True);time.sleep(3)
 return False
def process(keys,n=4):
 with cf.ThreadPoolExecutor(n)as pool:
  for i,s in enumerate(pool.map(grab,keys)):
   if i%10==0:print(i,len(keys),keys[i],s,flush=True)
def fname(ab):
 return next(a for a in groups if a.startswith(ab[0]) and int(a[-4:])==int(ab[1:]))
def ids(specs,ext=['jpg','txt']):
 return [f'{fname(k)}_frame{j}.{t}'for k,vs in specs.items() for j in vs for t in ext]
if __name__=='__main__':
 cv2.setNumThreads(1)
 specs={'k5':[0,72,163],'k1':[80],'k2':[61],'k3':[20],'k4':[123],'k6':[60],'k7':[75],'k8':[140],'k10':[30],'k20':[99],'h25':[15,90],'h28':[30,180],'h33':[88],'r80':[10,120],'r81':[50],'r85':[25],'r86':[87],'r88':[105]}
 keys=[k for k in ids(specs) if k in records]
 process(keys)
