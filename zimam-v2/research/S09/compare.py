"""Apply identical S08 baseline and candidate review engine. Validate all previous times."""
from pathlib import Path
import numpy as np,sys
from zimam_v2.core import ReviewEngine,Detection
from zimam_v2.sadeem_motion import Assisted
from zimam_v2.sadeem_s08 import Gate,load_params,classify
from zimam_v2.sadeem_s09 import separate,extend
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S09');old=p.parent/'S08'
prior=read(old/'comparison/final.json')
keys=list(prior['clips'])
new=['AZ1','AZ2','AZ3','IG1','IG4']
params=load_params(p/'backups/S08/fusion.npz')
names=[*prior['detectors'],'S09']
def convert(t):return Detection(t['label'],t['score'],tuple(t['box_xyxy']))
def run(k):
 origin=p if k in new else old
 src=read(origin/'evidence'/(k+'.json'))
 feats=np.load(origin/'evidence'/(k+'.npy'))
 raw=read(p/'predictions'/(k+'.json'))
 if k in new:
  older=read(origin/'evidence'/(k+'-older.json'))
  result={**older['results'],'S07':src['s07']}
 else:
  older=read(old/'comparison/verified'/(k+'.json'))
  result={a:v for a,v in older['results'].items() if a in names}
 assert older['sha256']==src['sha256']==raw['sha256']==sha(Path(src['path']))
 engine=ReviewEngine('sadeem',k)
 gate=Gate(engine.policy)
 m=Assisted(engine)
 plus=Assisted(ReviewEngine('sadeem',k))
 baseline=[];full=[];samples=[]
 for s,g in zip(src['samples'],raw['samples'],strict=True):
  assert s['frame']==g['frame']
  now=s['frame']/src['fps']
  ds=[];ev=[]
  for b in s['candidates']:
   ds.append(Detection('Fire-Smoke',b['score'],tuple(b['box'])))
   mov=b['motion'] if not b['flame'] else None
   a,z=classify(params,feats[b['index']],mov) if not b['flame'] else (None,None)
   ev.append((b['flame'],mov,a,z))
  kept,_=gate.step(now,ds,ev)
  baseline.extend(m.review.step(now,kept))
  primary=[convert(t) for t in s['regions']]
  more,conflicts=separate(g['rows'],primary)
  combined=extend(kept,more,primary+conflicts)
  full.extend(plus.review.step(now,combined))
  samples.append(dict(frame=s['frame'],primary=s['regions'],extras=[vars(v) for v in more],proposed=[vars(v) for v in combined[len(kept):]]))
  samples[-1]['conflicts']=[vars(v) for v in conflicts]
 m.finish();plus.finish()
 baseline=[e for e in baseline if e['event']=='review_requested']
 if 'S08' in result:
  assert [e['time_s'] for e in result['S08']]==[e['time_s'] for e in baseline],k
 result['S08']=baseline
 result['S09']=[e for e in full if e['event']=='review_requested']
 assert set(result)==set(names)
 out=p/'final'
 out.mkdir(exist_ok=True)
 file=out/(k+'.json')
 if not file.exists():write(file,dict(path=src['path'],sha256=src['sha256'],fps=src['fps'],results=result,samples=samples))
 print(k,len(samples),sum(len(s['proposed']) for s in samples),[(len(v),v[0]['time_s'] if v else '-') for a,v in result.items() if a in ['S08','S09'] or k in new],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:] or keys+new:run(k)
