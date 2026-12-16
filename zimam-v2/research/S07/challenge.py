"""Final exposure audit and comparison after excluding the overlapping D004 sequence."""
from images import *
from seqscan import items
from zimam_v2.sadeem_dense import DenseModel
import numpy as np
from zimam_v2.core import iou
s=read(q/'materials.json')
dense=read(q/'dense.json')
check=list(csv.DictReader((p/'crosscheck.csv').open()))
assert {Path(a['candidate']).stem.split('_')[0] for a in check if float(a['gray correlation 64x36'])>.965}=={'val05'}
clean=[r for r in s['mixed'] if r['source']!='val05']
overlap=[r for r in s['mixed'] if r['source']=='val05']
for r in [*clean,*overlap,*s['previous']]:r['outputs']['dense']=dense['predictions'][r['name']]
cloud=[]
for f,level,labels in items(p/'seq/train21'):
 # Bright wispy band across the top of the sky. The smoke bisects this band.
 refs=[dict(label=NAMES[t],box=[x,y,w,h]) for t,x,y,w,h in labels]
 refs.append(dict(label='cloud',box=[.0,.0,.88,.29]))
 cloud.append(dict(name='sky_'+f.stem,file=f.as_posix(),source='train21',mixed=True,refs=refs,outputs={}))
assert len(cloud)==16 and len(clean)==10
later=dense['late']
for k in list(s['weights']):
 f=q/('additional-'+k+'.json')
 if not f.exists():
  m=load_model('sadeem',p/('finetune/weights/best.pt' if k=='S07' else 'backups/'+k+'.pt'),**({k.lower():True} if k!='v1' else {}))
  records=cloud+([] if k=='S07' else later)
  write(f,dict(rows=predrows(m,records),sha256=s['weights'][k]))
  print(k,flush=True)
 doc=read(f)
 assert doc['sha256']==s['weights'][k]
 for r in cloud+([] if k=='S07' else later):r['outputs'][k]=doc['rows'][r['name']]
for k,ctor,path in [('S06-extra',RegionModel,'backups/S06-regions.pt'),('S07-extra',PatchModel,'regions/boxes.pt'),('dense',DenseModel,'regions/dense.pt')]:
 out=extra(ctor(p/path,'cuda:0'),cloud)
 for r in cloud:r['outputs'][k]=out[r['name']]
allkeys=[*s['weights'],'S06-extra','S07-extra','dense']
report={}
for g,rows in [('clean',clean),('similar',cloud),('exposed',overlap),('curated',clean+s['previous']),('late',later)]:
 report[g]={k:stats(rows,k) for k in allkeys if k in rows[0]['outputs']}
 print(g,'[fire frames, smoke TP, cloud TP, both]',{k:[z['classes']['fire']['localized_images'],z['classes']['smoke']['tp'],z['classes']['cloud']['tp'],z['mixed_both']] for k,z in report[g].items()})
write(q/'audited.json',dict(weights=s['weights'],similar=cloud,late=later,stats=report,removed='val05 / D004'))
