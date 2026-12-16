"""Replay S10, its parent, and fixed counterfactuals on exactly the saved RGB samples."""
from pathlib import Path
import sys, cv2
cv2.setNumThreads(2)
from zimam_v2.core import ReviewEngine,Detection,Policy
from zimam_v2.sadeem_compare import read,sha,write
from zimam_v2.sadeem_s10 import FirstReview,MIST_SHA,CONTEXT_SHA,pale_regions
p=Path('.local/sadeem/S10')
out=p/'release';out.mkdir(exist_ok=True)
def replay(k,save=True):
 src=read(p/'inference'/(k+'.json'))
 log=read(Path(src['log']))
 assert src['sha256']==log['sha256']==sha(Path(log['path']))
 assert src['weights']==MIST_SHA and src['context']==CONTEXT_SHA
 views=['S10','parent_head','no_warp','three_hits','untrimmed']
 cap=cv2.VideoCapture(log['path'])
 n=-1
 modes={v:FirstReview(ReviewEngine('sadeem',k,Policy(hits=4 if v=='three_hits' else 3))) for v in views}
 prior=log['results']['S09']
 events={v:[] for v in views}
 samples=[]
 for s,z in zip(log['samples'],src['samples'],strict=True):
  assert s['frame']==z['frame']
  now=s['frame']/log['fps']
  regular=[r for r in prior if abs(r['time_s']-now)<.0001]
  mats=[Detection(r['label'],r['score'],tuple(r.get('box_xyxy',r.get('box')))) for r in s['primary']+s['extras']+s['conflicts']]
  motion=z['camera']
  while n<s['frame']:
   assert cap.grab()
   n+=1
  ok,frame=cap.retrieve();assert ok
  refined={a:pale_regions(frame,z[a]) for a in ['parent','mist']}
  new=dict(frame=s['frame'],camera=motion,context=z['context'])
  for name,m in modes.items():
   cam=motion
   if name=='no_warp' and cam:cam=dict(matrix=[[1,0,0],[0,1,0]])
   rows=z['mist'] if name=='untrimmed' else refined['parent' if name=='parent_head' else 'mist']
   tracks,requests=m.step(now,cam,rows,z['context'],mats,regular)
   new[name]=tracks
   events[name].extend(regular+[e for e in requests if e['event']=='review_requested'])
  samples.append(new)
 cap.release()
 for m in modes.values():m.finish()
 data=dict(path=log['path'],source_log=src['log'],fps=log['fps'],sha256=log['sha256'],results={**log['results'],'S10':events.pop('S10')},ablation=events,samples=samples)
 if save and not (out/(k+'.json')).exists():write(out/(k+'.json'),data)
 print(k,len(samples),sum(s['camera']!=None for s in samples),sum(bool(s['S10']) for s in samples),sum(any(r['confirmed'] for r in s['S10'])for s in samples),[ev[0]['time_s'] if ev else '-' for ev in [prior,data['results']['S10'],*events.values()]],flush=True)
 return data
if __name__=='__main__':
 for k in sys.argv[1:] or sorted(t.stem for t in (p/'inference').glob('*.json')):replay(k)
