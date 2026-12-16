from images import *
from zimam_v2.sadeem_dense import DenseModel,DENSE_SHA
from seqscan import items
from zimam_v2.sadeem_patches import PatchModel
data=read(q/'materials.json')
model=DenseModel(p/'regions/dense.pt',device='cuda:0')
records=data['previous']+data['mixed']+data['training']
outs=extra(model,records)
for r in records:r['outputs']['dense']=outs[r['name']]
old=data['previous'];fresh=data['mixed']
groups={'combined':old+fresh,'mixed':fresh,'light':[r for r in old if r['light']],'fog':[r for r in old if any(b['label']=='fog' for b in r['refs'])],'steam':[r for r in old if r['source']=='G03'],'cloudsmoke':[r for r in fresh if r['source']=='val05']}
metrics={g:stats(rows,'dense') for g,rows in groups.items()}
for g,s in metrics.items():print(g,s['mixed_both'],{t:[x['tp'],x['fp'],x['fn'],x['flagged_negative']] for t,x in s['classes'].items() if t in ('smoke','fog','steam','cloud','flame')})
# Separate late acquisitions, no new training or calibration on these.
late=[]
for group in ['val01','train23','train22','train20']:
 for f,l,labels in list(items(p/'seq'/group)):
  late.append(dict(file=f.as_posix(),source=group,name=group+f.stem,refs=[dict(label=NAMES[t],box=[x,y,w,h]) for t,x,y,w,h in labels],outputs={},mixed=False))
plus=extra(model,late)
alt=extra(PatchModel(p/'regions/boxes.pt',device='cuda:0'),late)
base=load_model('sadeem',p/'finetune/weights/best.pt',s07=True)
for r in late:
 r['outputs']={'dense':plus[r['name']],'S07-extra':alt[r['name']],'S07':predict(base,r['file'])}
lm={k:stats(late,k)['classes']['smoke'] for k in ['dense','S07-extra','S07']}
print('late',[(k,s['tp'],s['fp'],s['fn']) for k,s in lm.items()])
write(q/'dense.json',dict(sha256=DENSE_SHA,metrics=metrics,predictions=outs,late=late,late_smoke=lm))
