"""Choose by fixed-threshold micro F1 on validation only, breaking ties by mAP50-95."""
import csv,shutil
from pathlib import Path
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s06 import protect,verify,S05_SHA
p=Path('.local/sadeem/S06')
protect(p)
m=verify(p/'data')
candidates={}
for key in ['finetune','head']:
 d=p/key
 a=read(d/'provenance.json')
 assert a['parent_sha256']==S05_SHA and a['manifest_sha256']==m and a['candidate_sha256']==sha(d/'weights/best.pt')
 info=read(d/'valid.json')['stats']
 tp,fp,fn=[sum(s[k] for s in info.values()) for k in ['tp','fp','fn']]
 hist=list(csv.DictReader((d/'results.csv').open()))
 best=max(hist,key=lambda s:float(s['metrics/mAP50-95(B)']))
 candidates[key]=dict(sha256=a['candidate_sha256'],tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn),map=float(best['metrics/mAP50-95(B)']),epoch=int(best['epoch']),epochs=len(hist))
chosen=max(candidates,key=lambda k:(candidates[k]['f1'],candidates[k]['map']))
out=p/'selected'
(out/'weights').mkdir(parents=True)
for rel in ['weights/best.pt','provenance.json','initial.json','results.csv','args.yaml','valid.json']:
 shutil.copyfile(p/chosen/rel,out/rel)
assert sha(out/'weights/best.pt')==candidates[chosen]['sha256']
write(out/'selection.json',dict(chosen=chosen,candidates=candidates))
print(chosen,candidates)
