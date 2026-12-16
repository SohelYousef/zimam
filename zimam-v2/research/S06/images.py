"""Comparable fixed-confidence evaluations, including previously unseen light smoke."""
import csv,sys
from pathlib import Path
from zimam_v2.sadeem_compare import read,write,sha,summarize,match,reference
from zimam_v2.sadeem_s06 import protect,verify,PREVIOUS,S05_SHA
from zimam_v2.sadeem_materials import NAMES,S06_SHA
from zimam_v2.video import load_model
p=Path('.local/sadeem/S06')
q=p/'comparison'
q.mkdir(exist_ok=True)
weights={**PREVIOUS,'S05':S05_SHA}
protect(p)
root=p/'data'
test=[r for r in csv.DictReader((root/'manifest.csv').open()) if r['split']=='test']
def predict(model,f):
 r=model.predict(str(f.resolve()),conf=.35,imgsz=640,iou=.7,half=False,save=False,verbose=False,device='cpu',augment=False)[0]
 return [dict(box=box,score=sc,label=r.names[int(c)]) for box,sc,c in zip(r.boxes.xyxyn.tolist(),r.boxes.conf.tolist(),r.boxes.cls.tolist(),strict=True)]
def all_boxes(r):
 l=root/'test/labels'/(r['name']+'.txt')
 assert sha(l)==r['label_sha256']
 return [dict(box=box,label=NAMES[int(s.split()[0])]) for s,box in zip(l.read_text().splitlines(),reference(l),strict=True)]
def binary(r,k):
 refs=[b['box'] for b in r['refs'] if b['label'] in ('smoke','flame')]
 preds=[a for a in r['outputs'][k] if a['label'] in ('smoke','flame','Fire-Smoke')]
 return dict(reference=refs,predictions=preds)
def strict(r,label):
 return dict(reference=[b['box'] for b in r['refs'] if b['label']==label],predictions=[a for a in r['outputs']['S06'] if a['label']==label])
def make(k):
 model=load_model('sadeem',p/('selected/weights/best.pt' if k=='S06' else 'backups/'+k+'.pt'),**({k.lower():True} if k!='v1' else {}))
 rows={}
 for r in test:
  f=root/'test/images'/(r['name']+'.jpg')
  assert sha(f)==r['sha256']
  rows[r['name']]=predict(model,f)
 write(q/(k+'-new.json'),dict(sha256=weights[k],rows=rows))
 print(k,'done',flush=True)
 if k!='S06':return
 old=read(p.parent/'S05/comparison/images.json')
 assert {**old['weights'],'S06':S06_SHA}==weights
 raw=old['rows'];new=[]
 for r in raw['S05']:
  f=p.parent/'S04/comparison'/r['group']/'test/images'/r['file']
  refs=reference(f.parent.parent/'labels'/(f.stem+'.txt'))
  assert refs==r['reference']
  preds=[a for a in predict(model,f) if a['label'] in ('smoke','flame')]
  new.append(dict(group=r['group'],file=r['file'],reference=refs,predictions=preds,**match(refs,preds)))
 raw['S06']=new
 assert len(new)==114
 write(q/'images.json',dict(weights=weights,rows=raw,summary={k:summarize(v) for k,v in raw.items()}))
 print('Legacy',summarize(new))
def compare():
 outputs={k:read(q/(k+'-new.json')) for k in weights}
 assert all(outputs[k]['sha256']==weights[k] for k in weights)
 rows=[dict(name=r['name'],source=r['source_id'],light=bool(int(r['light'])),refs=all_boxes(r),outputs={k:a['rows'][r['name']] for k,a in outputs.items()}) for r in test]
 per_class={k:summarize([strict(r,k) for r in rows]) for k in NAMES}
 for k,s in per_class.items():print(k,s['tp'],s['fp'],s['fn'])
 groups={'all':rows,'light':[r for r in rows if r['light']]}
 for cls in NAMES:groups[cls]=[r for r in rows if cls in [b['label'] for b in r['refs']]]
 stats={g:{k:summarize([binary(r,k) for r in group]) for k in outputs} for g,group in groups.items()}
 for g,aa in stats.items():
  print(g,'[matched,flagged,negative]',{k:[d['localized_images'],d['flagged_positive'],d['flagged_negative']] for k,d in aa.items()})
 for g in ['light','fog','steam','dust']:
  print(g,'raw S06 frames',{c:sum(any(b['label']==c for b in r['outputs']['S06']) for r in groups[g]) for c in NAMES})
 write(q/'materials.json',dict(weights=weights,rows=rows,classes=per_class,groups=stats))
if __name__=='__main__':
 if 'prior' in sys.argv:
  for k in weights:
   if not (q/(k+'-new.json')).exists():make(k)
 else:
  weights['S06']=S06_SHA
  assert read(p/'selected/provenance.json')['manifest_sha256']==verify(root)
  if not (q/'images.json').exists():make('S06')
  compare()
