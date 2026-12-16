import sys,csv,collections
from pathlib import Path
from zimam_v2.sadeem_s06 import verify,protect
from zimam_v2.sadeem_materials import NAMES
from zimam_v2.sadeem_train import offline_yolo
from zimam_v2.sadeem_compare import summarize,reference,read,sha,write
p=Path('.local/sadeem/S06')
root=p/'data'
for run in sys.argv[1:]:
 f=p/run/'weights/best.pt'
 meta=read(p/run/'provenance.json')
 assert meta['candidate_sha256']==sha(f) and meta['manifest_sha256']==verify(root)
 model=offline_yolo()(f.resolve(),task='detect')
 by={k:[] for k in NAMES}
 for im in sorted((root/'valid/images').glob('*.jpg')):
  label=root/'valid/labels'/(im.stem+'.txt')
  ref=list(zip([NAMES[int(x.split()[0])] for x in label.read_text().splitlines()],reference(label)))
  r=model.predict(str(im.resolve()),device='cpu',conf=.35,imgsz=640,verbose=False)[0]
  for key in NAMES:
   preds=[dict(box=b,score=s) for c,b,s in zip(r.boxes.cls.tolist(),r.boxes.xyxyn.tolist(),r.boxes.conf.tolist()) if NAMES[int(c)]==key]
   by[key].append(dict(file=im.stem,reference=[xy for k,xy in ref if k==key],predictions=preds))
 stats={k:summarize(rows) for k,rows in by.items()}
 print(run,{k:(s['tp'],s['fp'],s['fn']) for k,s in stats.items()})
 write(p/run/'valid.json',dict(stats=stats,by=by))
