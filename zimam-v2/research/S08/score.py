"""Pair S08 and spatial-only control at identical inputs and sampling times."""
from pathlib import Path
import sys,numpy as np
from collections import Counter
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s08 import Gate,load_params,classify,CLASSES
from zimam_v2.core import Detection,ReviewEngine
from zimam_v2.sadeem_motion import Assisted
p=Path('.local/sadeem/S08')
q=p/'evidence'
out=p/'comparison'/'verified';out.mkdir(exist_ok=True)
old=p.parent/'S07/comparison'
base=read(old/'final.json')
params=load_params(p/'selected/fusion.npz')
def evaluate(key):
 log=read(q/(key+'.json'))
 a=out/(key+'.json')
 features=np.load(q/(key+'.npy'),allow_pickle=False)
 if (old/('clip-'+key+'.json')).is_file():
  parent=read(old/('clip-'+key+'.json'))
  assert parent['weights']==base['weights']
  result=parent['results']
  assert [r['time_s'] for r in result['S07']]==[r['time_s'] for r in log['s07']]
 else:
  parent=read(q/(key+'-older.json'))
  assert parent['n']==len(log['samples'])
  result={**parent['results'],'S07':log['s07']}
 assert parent['sha256']==log['sha256']==sha(Path(log['path']))
 audit=[]
 for name in ['spatial','S08']:
  eng=ReviewEngine('sadeem',key)
  gate=Gate(eng.policy,appearance_only=name=='spatial')
  mode=Assisted(eng)
  hits=[]
  for s in log['samples']:
   now=s['frame']/log['fps']
   chosen=[];ev=[]
   for item in s['candidates']:
    chosen.append(Detection('Fire-Smoke',item['score'],tuple(item['box'])))
    m=item['motion'] if not item['flame'] else None
    x,y=classify(params,features[item['index']],m) if not item['flame'] else (None,None)
    ev.append((item['flame'],m,x,y))
   kept,trace=gate.step(now,chosen,ev)
   if name=='S08' and trace:audit.append(dict(frame=s['frame'],time=now,rows=trace))
   hits.extend(mode.review.step(now,kept))
  hits.extend(mode.finish())
  result[name]=[e for e in hits if e['event']=='review_requested']
 summary={k:[len(v),v[0]['time_s'] if v else None] for k,v in result.items()}
 print(key,len(log['samples']),*[summary[k] for k in ('S07','spatial','S08')],Counter(r['reason'] for t in audit for r in t['rows'] if r['held']),flush=True)
 if not a.exists():write(a,dict(source=key,path=log['path'],sha256=log['sha256'],n=len(log['samples']),fps=log['fps'],results=result,audit=audit))
def score_pairs(k):
 rows=read(p/'pairs'/(k+'.json'))
 assert all(r['part']=='test' for r in rows)
 z=np.load(p/'pairs'/(k+'.npy'))
 arr=[]
 for row,v in zip(rows,z,strict=True):
  a,b=classify(params,v,row['motion'])
  arr.append(dict(**row,spatial=CLASSES[int(a.argmax())],joint=CLASSES[int((a if b is None else b).argmax())],scores=None if b is None else b.tolist()))
 dest=out/('roi-'+k+'.json')
 if not dest.exists():write(dest,arr)
 print(k,rows[0]['label'],len(rows),Counter(r['spatial'] for r in arr),Counter(r['joint'] for r in arr),sum(r['motion'] is not None for r in arr))
if __name__=='__main__':
 for key in (sys.argv[1:] or [*base['clips'],'M6','MD8','UT8','WA8']):evaluate(key)
 if len(sys.argv)==1:
  for key in ['test05','test02','test03','train14','test04','F3','D3','WA8','G03']:score_pairs(key)
