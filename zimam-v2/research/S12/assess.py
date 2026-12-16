"""Evaluate without changing the prior replays. Newly collected clips use a nominal display clock."""
from pathlib import Path
import sys,csv,math,json
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_s12 import Recovery,LIGHT_SHA
from zimam_v2.core import iou,Detection,ReviewEngine
p=Path('.local/sadeem/S12');old=p.parent/'S11'
archive=read(old/'results.json')
fresh={f.stem:read(f) for f in (p/'media').glob('*.json')}
keys=list(archive['clips'])+sorted(fresh)
names=archive['versions']+['S12']
def convert(r):return Detection(r['label'],r['score'],tuple(r.get('box_xyxy',r.get('box'))))
def compute(k):
 path=p/'measurements'/(k+'.json')
 a=read(path);log=read(Path(a['origin']))
 assert log['sha256']==a['sha256'] and a['model']==LIGHT_SHA
 rec=Recovery(ReviewEngine('sadeem',k))
 new=[];samples=[];early=False
 for s,t in zip(a['samples'],log['samples'],strict=True):
  assert s['frame']==t['frame']
  now=s['frame']/log['fps']
  req=[e for e in log['results']['S11'] if abs(e['time_s']-now)<.0001 and not (early and e.get('route')=='verified_motion')]
  extra,events=rec.step(now,t['camera'],s['light'],[convert(b) for b in s['material']],t['S11'],req)
  added=[e for e in events if e['event']=='review_requested']
  if added:early=True
  new.extend(req+added)
  samples.append(dict(frame=t['frame'],camera=t['camera'],truth=t['truth'],S11=t['S11'],S12=t['S11']+extra))
 rec.finish()
 return dict(path=log['path'],sha256=log['sha256'],origin=a['origin'],fps=log['fps'],samples=samples,results={**log['results'],'S12':new})
def canonical(log):
 # Each replay has a new session UUID in its case identifier.
 requests=[{k:v for k,v in row.items() if k!='case_id'} for row in log['results']['S12']]
 return dict(log,results={**log['results'],'S12':requests})
def stat(log,name):
 hit=n=strict=links=fast=opps=longest=boxes=0
 seen={};prev=False;first=None
 for s in log['samples']:
  rows=s[name];boxes+=len(rows)
  if not s['truth']:seen={};prev=False;continue
  n+=1
  valid=[r for r in rows if iou(r['box_xyxy'],s['truth'])>=.30]
  hit+=int(bool(valid))
  strict+=int(any(iou(r['box_xyxy'],s['truth'])>=.50 for r in valid))
  if first is None and valid:first=round(s['frame']/log['fps'],4)
  curr={r['track_id']:1+seen.get(r['track_id'],0)for r in valid}
  paired=bool(set(curr)&set(seen))
  rapid=prev and bool(s['camera']) and s['camera']['shift']>=.06
  opps+=int(rapid);fast+=int(rapid and paired);links+=int(paired)
  longest=max([longest]+list(curr.values()));seen=curr;prev=True
 return dict(boxes=boxes,labeled=n,localized=hit,iou50=strict,first=first,links=links,fast=fast,opportunities=opps,streak=longest)
def summary(k,log):
 group=fresh[k]['group'] if k in fresh else archive['clips'][k]['kind']
 vv={}
 for v in names:
  arr=log['results'][v]
  prev=archive['clips'][k]['versions'][v]if k not in fresh and v!='S12' else {}
  vv[v]=dict(count=len(arr),time=arr[0]['time_s'] if arr else None,box=arr[0]['box_xyxy'] if arr else None,offset=prev.get('offset'))
  if prev:assert vv[v]['count']==prev['count'] and vv[v]['time']==prev.get('time'),(k,v)
 data=dict(kind=group,sha256=log['sha256'],fps=log['fps'],n=len(log['samples']),versions=vv,metrics={v:stat(log,v)for v in ['S11','S12']})
 return data
def show(k,it):
 print(k,it['kind'],[(z['boxes'],z['localized'],z['iou50'],z['links'],z['fast']) for z in it['metrics'].values()],[(it['versions'][v]['count'],it['versions'][v]['time'])for v in ['S11','S12']])
if __name__=='__main__':
 for k in sys.argv[1:] or keys:
  if (p/'measurements'/(k+'.json')).exists() and k not in ['PALE12','SIDE12','CLEAN12']:show(k,summary(k,compute(k)))
