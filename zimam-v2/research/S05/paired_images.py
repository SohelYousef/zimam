import json
from pathlib import Path
from zimam_v2.sadeem_s05 import PREVIOUS,protect
from zimam_v2.sadeem_compare import evaluate_images,read,write,summarize
from zimam_v2.sadeem_data import sha,verify
from zimam_v2.sadeem_train import offline_yolo
p=Path('.local/sadeem/S05')
q=p/'comparison'
q.mkdir(exist_ok=True)
w=p/'finetune/weights/best.pt'
protect(p)
assert sha(w)=='ba33d3aa25bc5500ec9380be51bf7c171f3aa3d2dc4916aad31c1590a74f1377'
model=offline_yolo()(w.resolve(),task="detect")
old=p.parent/'S04/comparison'
results={key:[] for key in [*PREVIOUS,'S05']}
for group,origin in zip(['prior','web','new'],['S02','S03','S04']):
 data=p.parent/origin/'data'
 verify(data)
 files=sorted((old/group/'test/images').glob('*.jpg'))
 for f in files:
  for ext,sub in [('.jpg','images'),('.txt','labels')]:
   rel=Path('test')/sub/(f.stem+ext)
   assert sha(old/group/rel)==sha(data/rel)
 rows=evaluate_images(model,files,'cpu')
 for key,d in PREVIOUS.items():
  x=read(old/f'{key}-{group}.json')
  assert x['sha256']==d and [(r['file'],r['reference']) for r in x['rows']]==[(r['file'],r['reference']) for r in rows]
  results[key].extend([dict(group=group,**r) for r in x['rows']])
 results['S05'].extend([dict(group=group,**r) for r in rows])
 print(group,summarize(rows),flush=True)
summary={k:summarize(r) for k,r in results.items()}
print(summary['S05'])
write(q/'images.json',dict(weights=dict(**PREVIOUS,S05=sha(w)),rows=results,summary=summary))
