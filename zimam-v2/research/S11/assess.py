"""Paired replay, smoke boxes and track continuity, identical frame IDs and timestamps."""
from pathlib import Path
import sys, csv, json, re
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s11 import StableReview,Quality,QUALITY_SHA,project
from zimam_v2.core import ReviewEngine,iou
from references import box,marks
p=Path('.local/sadeem/S11');old=p.parent/'S10';q=p/'release';q.mkdir(exist_ok=True)
original=read(old/'results.json')
fresh={'YARD11':'fire','TURN11':'fire','WISP11':'fire','PASS11':'fire','ICE11':'clear11','SEA11':'clear11'}
names=original['versions']+['S11']
keys=list(original['clips'])+list(fresh)
cut=Quality(p/'selected').cut
def compute(k,save=True):
 d=read(p/'measurements'/(k+'.json'));a=read(Path(d['origin']));b=read(Path(a['source_log']))
 assert d['weights']==QUALITY_SHA and d['sha256']==a['sha256']==b['sha256']
 review=StableReview(ReviewEngine('sadeem',k),cut)
 standard=a['results']['S09'];events=[];samples=[]
 for s,r,t in zip(d['samples'],a['samples'],b['samples'],strict=True):
  assert s['frame']==r['frame']==t['frame']
  now=s['frame']/a['fps'];regular=[e for e in standard if abs(e['time_s']-now)<.0001]
  split=len(r['S10'])+sum(t0['label']=='smoke' for t0 in t['primary'])
  rows=[dict(z,origin='supplement') if j>=split else z for j,z in enumerate(s['rows'])]
  tracks,more=review.step(now,s['camera'],rows,regular)
  events.extend(regular+[e for e in more if e['event']=='review_requested'])
  parent=[dict(box_xyxy=z.get('box_xyxy',z.get('box')),origin='detector') for z in t['primary']+t['extras'] if z['label']=='smoke']+r['S10']
  samples.append(dict(frame=s['frame'],camera=s['camera'],S10=parent,S11=tracks,truth=box(k,now)))
 review.finish()
 log=dict(path=a['path'],sha256=d['sha256'],fps=a['fps'],origin=d['origin'],samples=samples,results={**a['results'],'S11':events})
 if save and not (q/(k+'.json')).exists():write(q/(k+'.json'),log)
 return log
def stat(k,log,name):
 # <= S09 smoke boxes have no native track ID.
 n=hits=strict=links=fast=matched=unmatched=extra=0
 seen=set();before=None;longest=streak=0;first=None;ious=[]
 for s in log['samples']:
  rows=s[name]
  extra+=len(rows)
  truth=s['truth']
  if not truth:
   seen=set();before=None;streak=0;continue
  n+=1
  valid=[r for r in rows if iou(truth,r['box_xyxy'])>=.30]
  hits+=int(bool(valid))
  unmatched+=len(rows)-int(bool(valid))
  strict+=int(any(iou(truth,r['box_xyxy'])>=.5 for r in rows))
  if first is None and valid:first=round(s['frame']/log['fps'],4)
  curr={r['track_id'] for r in valid if r.get('track_id') is not None}
  common=curr&seen;motion=s['camera']
  if common:
   linked=max(common,key=lambda j:iou(truth,next(r['box_xyxy'] for r in valid if r.get('track_id')==j)))
   links+=1;streak+=1
   if motion and motion['shift']>=.06:
    fast+=1
    prev=next(r['box_xyxy'] for r in before if r.get('track_id')==linked)
    pred=project(prev,motion['matrix'])
    target=next(r['box_xyxy'] for r in valid if r.get('track_id')==linked)
    if pred:ious.append(iou(pred,target))
  else:streak=int(bool(curr))
  longest=max(longest,streak)
  if before is not None and motion and motion['shift']>=.06:matched+=1
  seen=curr;before=valid
 return dict(boxes=extra,labeled=n,localized=hits,iou50=strict,unmatched=unmatched,first=first,links=links,fast=fast,opportunities=matched,streak=longest,aligned=round(sum(ious)/len(ious),4) if ious else None)
def brief(k,log):
 cat=fresh[k] if k in fresh else original['clips'][k]['kind']
 item=dict(n=len(log['samples']),kind=cat,fps=log['fps'],sha256=log['sha256'],versions={},metrics={n:stat(k,log,n)for n in ('S10','S11')})
 for name in names:
  arr=log['results'][name]
  z=dict(count=len(arr))
  if arr:z.update(time=arr[0]['time_s'],box=arr[0]['box_xyxy'])
  if k not in fresh and name!='S11':
   prior=original['clips'][k]['versions'][name]
   assert z['count']==prior['count'] and z.get('time')==prior.get('time')
  item['versions'][name]=z
 return item
def report(k,it):
 print(k,[(z['boxes'],z['localized'],z['iou50'],z['fast'],z['streak'])for z in it['metrics'].values()],[it['versions'][n].get('time') for n in ('S09','S10','S11')],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:] or keys:
  if (p/'measurements'/(k+'.json')).exists():
   item=brief(k,compute(k,save=False));report(k,item)
