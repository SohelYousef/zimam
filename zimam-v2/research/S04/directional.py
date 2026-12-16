"""Post-hoc sensitivity analysis. No retraining or choice of new thresholds."""
from pathlib import Path
from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_motion import Assisted,directional_only
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.video import S04_SHA
q=Path(__file__).resolve().parent/'comparison'
out={}
for key,count in read(q/'video-complete.json')['counts'].items():
 src=q/f'clip-{key}.json'
 log=read(src)
 assert log['weights']['S04']==S04_SHA and len(log['samples'])==count
 result={}
 for name in ['detail','directional']:
  engine=Assisted(ReviewEngine('sadeem',key))
  events=[]
  for sample in log['samples']:
   raw=sample['raw']
   selected=[Detection('Fire-Smoke',d['score'],tuple(d['box'])) for d in raw if d['score']>=.35]
   for row in sample['detail']:
    conf=row['confidence'] if row['kind']=='detail' else next(d['score'] for d in raw if d['box']==row['box'])
    selected.append(Detection('Fire-Smoke',conf,tuple(row['box'])))
   if name=='directional':
    selected,_=directional_only(selected,sample['detail'])
   events.extend(engine.review.step(sample['frame']/log['fps'],selected))
  events.extend(engine.finish())
  requests=[e for e in events if e['event']=='review_requested']
  if name=='detail':
   assert [(r['time_s'],r['box_xyxy']) for r in requests]==[(r['time_s'],r['box_xyxy']) for r in log['results']['detail']['requests']]
  else:
   out[key]=dict(requests=requests,events=events,source_log=sha(src))
   print(key,len(requests),[(r['time_s'],r['box_xyxy']) for r in requests[:1]])
write(q/'directional-eval.json',out)
