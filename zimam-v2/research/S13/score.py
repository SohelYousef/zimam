"""Evaluate the extra classifiers at every S12 archive timestamp on the same RGB pixels."""
from pathlib import Path
import cv2, torch, json, hashlib, sys, time
from zimam_v2.sadeem_s13 import Head, pooled, HEAD_SHA
from zimam_v2.sadeem_s09 import features
from zimam_v2.sadeem_patches import visual, encode
p=Path('.local/sadeem/S13'); old=p.parent/'S12'; dest=p/'scores';dest.mkdir(exist_ok=True)
def read(f):return json.loads(Path(f).read_bytes())
@torch.inference_mode()
def run(key):
 file=dest/(key+'.json')
 if file.is_file():
  assert read(file)['sha']==HEAD_SHA
  return
 if key=='user':
  data=read(p/'user.json');path='SADEEM-Inbox/01-smoke/1.mp4';expected=None
 else:
  base=read(old/'release'/f'{key}.json')
  f=old/'s10logs'/f'{key}.json'
  log=read(f if f.exists() else read(base['origin'])['origin'])
  first=read(log['source_log'])
  path=base['path'];expected=base['sha256']
  assert first['sha256']==expected
  data=[]
  for s,a in zip(base['samples'],first['samples'],strict=True):
   idx=s['frame'];assert idx==a['frame']
   stamp=idx/base['fps']
   boxes=s['S12']+[dict(label=b['label'],score=b['score'],box_xyxy=b.get('box_xyxy',b.get('box'))) for b in a['primary']+a['extras'] if b['label']!='smoke']
   data.append(dict(frame=idx,at=stamp,boxes=boxes,camera=s['camera'],events=[e for e in base['results']['S12']if abs(e['time_s']-stamp)<.00015]))
  assert sum(len(s['events'])for s in data)==len(base['results']['S12'])
 with open(path,'rb')as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 assert expected is None or expected==sha
 cap=cv2.VideoCapture(path);i=-1;batch=[]
 def flush():
  if not batch:return
  g=features(encode(net,[im for im,s in batch])).cpu().numpy()
  for (im,s),grid in zip(batch,g,strict=True):
   s['candidates']=head.candidates(im,grid)
   for b in s['boxes']:
    if b['label'] in ('smoke','fog'):b['mist_score']=head.predict('fog',pooled(grid,b['box_xyxy']))
  batch.clear()
 for s in data:
  while i<s['frame']:
   assert cap.grab(),(key,i)
   i+=1
  ok,im=cap.retrieve();assert ok
  batch.append((im,s))
  if len(batch)==7:flush()
 flush();cap.release()
 file.write_text(json.dumps(dict(sha=HEAD_SHA,path=path,source_sha=sha,samples=data),separators=(',',':')))
 print(key,len(data),round(time.monotonic()-started,1),flush=True)
if __name__=='__main__':
 started=time.monotonic();cv2.setNumThreads(3);torch.set_num_threads(2)
 head=Head(p/'regions.npz')
 net=visual(old/'selected/dino','cuda')
 for k in ['user']+list(read(old/'final.json')['clips']):run(k)
