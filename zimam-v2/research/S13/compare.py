from pathlib import Path
import hashlib,json,csv,math
from collections import Counter
from zimam_v2.sadeem_s13 import Incidents,refine,HEAD_SHA
from zimam_v2.core import iou
p=Path('.local/sadeem/S13'); old=p.parent/'S12'
def load(f):return json.loads(Path(f).read_bytes())
prior=load(old/'final.json')
allkeys=list(prior['clips'])
versions=prior['versions']+['S13']
rows=list(csv.DictReader(open(old/'all-versions.csv',encoding='utf-8-sig')))
assert len(rows)==600
def assess(key):
 d=load(p/'scores'/f'{key}.json')
 assert d['sha']==HEAD_SHA
 if key!='user': assert d["source_sha"]==prior["clips"][key]["sha256"]
 c=Incidents();events=[];counts=[Counter(),Counter()]; track_ok=[0,0]
 for s in d['samples']:
  boxes=refine(s['boxes'],s['candidates'])
  new=c.step(s['at'],boxes,s['camera'],s['events'])
  events+=new
  for i,b in enumerate((s['boxes'],boxes)):
   counts[i].update(t['label'] for t in b)
  s['new']=boxes
 a=[r for r in events if r['event']=='review_requested']
 updates=[r for r in events if r['event']=='incident_update']
 if key!='user':
  log=load(old/'release'/f'{key}.json')
  assert len(d['samples'])==len(log['samples'])
  for item,s in zip(log['samples'],d['samples'],strict=True):
   if item['truth']:
    for i,b in enumerate((s['boxes'],s['new'])):
     track_ok[i]+=int(any(r['label']=='smoke' and iou(item['truth'],r['box_xyxy'])>=.30 for r in b))
 return dict(samples=len(d['samples']),first=a[0] if a else None,count=len(a),updates=len(updates),boxes=counts,matched=track_ok,records=a+updates)
scores={k:assess(k) for k in allkeys}
for k in allkeys:
 ref=next(r for r in rows if r['key']==k and r['version']=='S12')
 r=scores[k];first=r['first']
 assert r['samples']==int(ref['samples'])
 keep=first and first['time_s']==float(ref['first_request_video_s'] or -1)
 rows.append(dict(ref,version='S13',requests=r['count'],first_request_video_s=first['time_s']if first else '',source_frame_index=ref['source_frame_index']if keep else '',archive_offset_s=ref['archive_offset_s']if keep else '',first_request_box=json.dumps(first['box_xyxy'])if first else ''))
assert len(set((a['key'],a['version'])for a in rows))==650 and sum(v['samples']for v in scores.values())==4689
def csvout(file,rr):
 with (p/file).open('w',encoding='utf-8-sig',newline='')as f:
  wr=csv.DictWriter(f,fieldnames=rr[0].keys());wr.writeheader();wr.writerows(rr)
csvout('all-versions.csv',sorted(rows,key=lambda a:(allkeys.index(a['key']),versions.index(a['version']))))
stats=[]
for name in versions:
 rr=[r for r in rows if r['version']==name]
 def hits(group):return sum(int(r['requests'])>0 for r in rr if r['group']==group)
 result=dict(version=name,old_positive=hits('positive'),negative_clips=hits('negative'),negative_alerts=sum(int(r['requests'])for r in rr if r['group']=='negative'),edmonton=hits('fire'),heinola=hits('blind12'),any_clip=sum(int(r['requests'])>0 for r in rr),alerts=sum(int(r['requests'])for r in rr))
 stats.append(result);print(*result.values())
csvout('summary.csv',stats)
for k in allkeys:
 ref=next(r for r in rows if r['key']==k and r['version']=='S12')
 if scores[k]['matched'][0]!=scores[k]['matched'][1] or bool(int(ref['requests']))!=bool(scores[k]['count']):print('changed',k,scores[k]['matched'],ref['requests'],scores[k]['count'])
print('negative boxes',sum(scores[r['key']]['boxes'][1]['flame'] for r in rows if r['version']=='S13' and r['group']=='negative'))
# Manual approximate reference for the main visible flame in the 272 x 153 review grid.
gt={960:[106,117,123,133],1020:[151,119,164,136],1080:[137,97,151,117],1140:[127,82,141,100],1170:[120,99,141,129],1200:[106,116,142,153],1230:[99,74,139,117],1260:[102,30,136,68],1290:[109,30,134,65],1320:[168,36,204,76],1350:[222,61,251,98],1380:[224,65,251,98],1440:[181,68,202,95],1500:[137,67,152,83],1560:[137,82,149,100]}
manual=[]
for n,box in gt.items():
 b=[v/div for v,div in zip(box,[272,153,272,153])]
 rr=dict(frame=n,reference=json.dumps(b))
 for f,name in [('user.json','S12'),('user-live.json','S13')]:
  s=load(p/f)[n//10];assert s['frame']==n
  rr[name]=round(max((iou(b,x['box_xyxy']) for x in s['boxes']if x['label']=='flame'),default=0),4)
 manual.append(rr)
csvout('user-flame.csv',manual)
print('matches',sum(r['S13']>=.30 for r in manual),sum(r['S13']>=.50 for r in manual))
user=assess('user')
test=load(p/'user-live.json')
assert len(test)==393
for tag in ['incident_update','review_requested']:
 assert [e['time_s']for e in user['records']if e['event']==tag]==[e['time_s']for r in test for e in r['events']if e['event']==tag]
print('user',user['count'],user['updates'],user['boxes'])
print('alert updates',sum(v['updates']for v in scores.values()))
print('fog test',scores['F3']['boxes'],'pale',scores['PALE12']['matched'])
(p/'comparison.json').write_text(json.dumps(dict(versions=versions,metrics=stats,clips=scores,user=user),indent=2))
