"""Fixed paired tests for S07. Select the best checkpoint before invoking the new detector."""
import csv,sys,cv2
from pathlib import Path
from zimam_v2.sadeem_compare import read,write,sha,reference,summarize,match
from zimam_v2.sadeem_s07 import NAMES,S06_SHA,S07_SHA,protect,verify
from zimam_v2.sadeem_s06 import S05_SHA,PREVIOUS
from zimam_v2.sadeem_patches import PatchModel,PATCH_SHA
from zimam_v2.sadeem_regions import RegionModel,REGION_SHA
from zimam_v2.video import load_model
p=Path('.local/sadeem/S07')
prev=p.parent/'S06'
q=p/'comparison'
q.mkdir(exist_ok=True)
weights={**PREVIOUS,'S05':S05_SHA,'S06':S06_SHA}
protect(p)
prior=read(prev/'comparison/materials.json')
assert prior['weights']==weights
form=list(csv.DictReader((p/'data/manifest.csv').open()))
def sample(r):
 f=p/'data'/r['split']/'images'/(r['name']+'.jpg')
 l=f.parent.parent/'labels'/(f.stem+'.txt')
 assert sha(f)==r['sha256'] and sha(l)==r['label_sha256']
 refs=[dict(label=NAMES[int(t.split()[0])],box=box) for t,box in zip(l.read_text().splitlines(),reference(l),strict=True)]
 return dict(name=r['name'],source=r['source_id'],refs=refs,outputs={},light=False,mixed=bool(int(r['mixed'])),file=f.as_posix())
fresh=[sample(r) for r in form if r['split']=='test']
for r in prior['rows']:
 r.update(file=(prev/'data/test/images'/(r['name']+'.jpg')).as_posix(),mixed=len(set(b['label'] for b in r['refs']))>1)
def predict(model,f):
 r=model.predict(str(Path(f).resolve()),conf=.35,imgsz=640,iou=.7,half=False,save=False,verbose=False,device='cpu',augment=False)[0]
 return [dict(box=box,score=sc,label=r.names[int(c)]) for box,sc,c in zip(r.boxes.xyxyn.tolist(),r.boxes.conf.tolist(),r.boxes.cls.tolist(),strict=True)]
def predrows(model,rows):return {r['name']:predict(model,r['file']) for r in rows}
def baseline(k):
 file=q/(k+'-mixed.json')
 if file.exists():return
 model=load_model('sadeem',p/'backups'/(k+'.pt'),**({k.lower():True} if k!='v1' else {}))
 write(file,dict(sha256=weights[k],rows=predrows(model,fresh)))
 print(k,'20 paired',flush=True)
def extra(model,group):
 out={}
 for i in range(0,len(group),5):
  batch=group[i:i+5]
  preds=model.predict([cv2.imread(r['file']) for r in batch])
  for r,v in zip(batch,preds,strict=True):out[r['name']]=v
 return out
def legacy(model):
 a=read(prev/'comparison/images.json')
 assert a['weights']==weights
 rows=[]
 for r in a['rows']['S06']:
  f=p.parent/'S04/comparison'/r['group']/'test/images'/r['file']
  refs=reference(f.parent.parent/'labels'/(f.stem+'.txt'))
  assert refs==r['reference']
  preds=[d for d in predict(model,f) if d['label'] in ('smoke','flame')]
  rows.append(dict(group=r['group'],file=r['file'],reference=refs,predictions=preds,**match(refs,preds)))
 assert len(rows)==114
 a['weights']['S07']=S07_SHA;a['rows']['S07']=rows;a['summary']['S07']=summarize(rows)
 write(q/'images.json',a)
 print('114',a['summary']['S07'],flush=True)
def data_for(r,k,label):
 labels=['Fire-Smoke','flame','smoke'] if label=='fire' else [label]
 return dict(reference=[b['box'] for b in r['refs'] if b['label'] in labels],
             predictions=[b for b in r['outputs'][k] if b['label'] in labels])
def stats(rows,k):
 per={t:summarize([data_for(r,k,t) for r in rows]) for t in [*NAMES,'fire']}
 both=sum(all(match(**dict(refs=s['reference'],predictions=s['predictions']))['tp']>0 for s in
           [data_for(r,k,t) for t in set(d['label'] for d in r['refs'])]) for r in rows if r['mixed'])
 return dict(classes=per,mixed_both=both)
def merge():
 old=prior['rows']
 train=[]
 for k in ['train15','train11','train08','train13','U1','F1','D2','T4','M5','uav-S1']:
  g=[r for r in form if r['split']=='train' and r['source_id']==k and (k!='train15' or r['origin']=='FireMan')]
  train.append(sample(g[len(g)//2]))
 for k in weights:
  previous=read(q/(k+'-mixed.json'));assert previous['sha256']==weights[k]
  for r in fresh:r['outputs'][k]=previous['rows'][r['name']]
 for k,f,h in [('S06-extra','S06-regions.json',REGION_SHA),('S07-extra','S07-regions.json',PATCH_SHA),('S07','S07-detections.json',S07_SHA)]:
  d=read(q/f);assert d['sha256']==h
  for r in fresh+old+([] if k=='S06-extra' else train):
   r['outputs'][k]=d['rows'][r['name']]
 groups=dict(previous=old,mixed=fresh,light=[r for r in old if r['light']],fog=[r for r in old if r['source'] in ('P03','P06','F3','Z01','Z02','Z03')],steam=[r for r in old if r['source']=='G03'],cloudsmoke=[r for r in fresh if r['source']=='val05'])
 keys=[*weights,'S07','S06-extra','S07-extra']
 results={g:{k:stats(rows,k) for k in keys} for g,rows in groups.items()}
 for k in keys:
  print(k,'focus [smoke TP, fog fire, steam fire, mixed fire TP, cloud TP, both]',[results[g][k]['classes'][t][m] for g,t,m in [('light','smoke' if k in keys[5:] else 'fire','tp'),('fog','fire','flagged_negative'),('steam','fire','flagged_negative'),('mixed','fire','tp'),('mixed','cloud','tp')]],results['mixed'][k]['mixed_both'])
 for k in keys[-3:]:
  print(k,{t:[s['tp'],s['fp'],s['fn']] for t,s in stats(old+fresh,k)['classes'].items()})
 write(q/'materials.json',dict(weights={**weights,'S07':S07_SHA},results=results,combined={k:stats(old+fresh,k) for k in keys},previous=old,mixed=fresh,training=train))
if __name__=='__main__':
 if 'prior' in sys.argv:
  for k in weights:baseline(k)
  a=read(prev/'comparison/regions.json')
  assert a['sha256']==REGION_SHA
  extra06=extra(RegionModel(p/'backups/S06-regions.pt','cpu'),fresh)
  write(q/'S06-regions.json',dict(sha256=REGION_SHA,rows={**a['predictions'],**extra06}))
 elif 'merge' in sys.argv:merge()
 else:
  train=[]
  for k in ['train15','train11','train08','train13','U1','F1','D2','T4','M5','uav-S1']:
   g=[r for r in form if r['split']=='train' and r['source_id']==k and (k!='train15' or r['origin']=='FireMan')]
   train.append(sample(g[len(g)//2]))
  allrows=prior['rows']+fresh+train
  if 'patch' in sys.argv:
   a=extra(PatchModel(p/'regions/boxes.pt','cuda:0'),allrows)
   write(q/'S07-regions.json',dict(sha256=PATCH_SHA,rows=a))
  else:
   assert verify(p/'data')==read(p/'finetune/provenance.json')['manifest_sha256']
   model=load_model('sadeem',p/'finetune/weights/best.pt',s07=True)
   write(q/'S07-detections.json',dict(sha256=S07_SHA,rows=predrows(model,allrows)))
   legacy(model)
