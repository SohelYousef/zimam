"""Compile eight-version results, preserving clip and date distinctions."""
from pathlib import Path
from collections import Counter
import csv,re,json
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_s08 import FUSION_SHA
p=Path('.local/sadeem/S08')
prev=p.parent/'S07'
old=read(prev/'comparison/final.json')
q=p/'comparison/verified'
hist=list(old['clips'])
keys=[*hist,'M6','UT8','WA8','MD8']
names=[*old['weights'],'S08']
assert len(names)==8
d={k:read(q/(k+'.json')) for k in keys}
pos=[k for k in hist if not old['clips'][k]['negative']]
neg=[k for k in hist if k not in pos]
assert len(pos)==10 and len(neg)==8
assert sum(d[k]['n'] for k in hist)==3071
for k in keys:
 initial=read(p/'comparison/final'/(k+'.json'))
 for name in names+['spatial']:
  assert [r['time_s'] for r in d[k]['results'][name]]==[r['time_s'] for r in initial['results'][name]]
def count(k,name):return len(d[k]['results'][name])
def offset(k,idx):
 if k not in ('H01','H03','H10','W12','W18'):return None
 item=sources[k]
 if 'offset' in item:return item['offset'][idx]
 txt=(p.parent/'S03/research'/(item['event']+'.html')).read_text('utf-8')
 return [int(t[1]) for t in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',txt)][idx]
def summary(k,name):
 v=d[k]['results'][name]
 if not v:return dict(count=0)
 first=v[0];n=round(first['time_s']*d[k]['fps'])
 return dict(count=len(v),time=first['time_s'],frame=n,offset=offset(k,n),box=first['box_xyxy'],score=first['score'])
sources={**videos(p.parent/'S04'),**read(p.parent/'S05/fresh.json'),'M6':read(p.parent/'S06/media/M6.json')}
for k in ['MD8','UT8','WA8']:sources[k]=read(p/'media'/(k+'.json'))
table={};clips={}
for name in names+['spatial']:
 rec=dict(coverage=sum(count(k,name)>0 for k in pos),false_clips=sum(count(k,name)>0 for k in neg),wrong=sum(count(k,name) for k in neg))
 if name in old['video']:assert rec==old['video'][name]
 table[name]=dict(**rec,positive_requests=sum(count(k,name) for k in pos),**{k:count(k,name) for k in keys if k not in hist})
 print(name, list(table[name].values()))
for k in keys:
 cat='positive' if k in pos else 'negative' if k in neg else 'haze' if k=='MD8' else 'separate'
 clips[k]=dict(n=d[k]['n'],category=cat,sha256=d[k]['sha256'],data={n:summary(k,n) for n in names+['spatial']})
for k in pos:
 a,b=[clips[k]['data'][n] for n in ['S07','S08']]
 if a.get('time')!=b.get('time'):print(k,a['time'],b['time'],a['offset'],b['offset'])
rois={}
for f in sorted(q.glob('roi-*.json')):
 a=read(f)
 rois[a[0]['source']]=dict(label=a[0]['label'],n=len(a),spatial=Counter(t['spatial'] for t in a),fused=Counter(t['joint'] for t in a),motion=sum(t['motion'] is not None for t in a))
print('new',sum(d[k]['n'] for k in ['MD8','WA8','UT8']))
if __name__=='__main__':
 write(p/'comparison/final.json',dict(detectors={**old['weights'],'S08':old['weights']['S07']},fusion_sha256=FUSION_SHA,video=table,clips=clips,regions=rois,
    static_images={**old['historical_images'],'S08':old['historical_images']['S07']},static_basis='S08 uses unchanged S07 detector. No temporal verification on individual images.'))
 with (p/'comparison/results.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['source','category','samples','version','requests','first_in_video_s','original_offset_s','sha256'])
  for k,clip in clips.items():
   for name,v in clip['data'].items():w.writerow([k,clip['category'],clip['n'],name,v['count'],v.get('time'),v.get('offset'),clip['sha256']])
 with (p/'sources.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['id','source','url','credit','usage','start_s','end_s','source_sha256','excerpt_sha256'])
  for key,credit,usage in [('WA8','USGS / UAS footage Angie Diefenbach, video Liz Westby','Mixed rights. Local silent excerpt for evaluation only.'),('UT8','USGS','Public domain'),('MD8','NASA / Francis Reddy','NASA media guidelines. Local evaluation only.')]:
   item=sources[key]
   parent=read(p/'media'/(item['origin']+'.json'))
   assert item['parent']==parent['sha256']==sha(Path(parent['path']))
   w.writerow([key,item['source'],parent['url'],credit,usage,item['start'],item['end'],item['parent'],item['sha256']])
