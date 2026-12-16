"""Summaries for all ten versions. Original summaries and timestamps remain intact."""
from pathlib import Path
import csv,json,re
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.core import iou
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_s10 import MIST_SHA,CONTEXT_SHA
from references import box
p=Path('.local/sadeem/S10')
old=p.parent/'S09'
archive=read(old/'results.json')
names=archive['versions']+['S10']
new={'NX2':'test','RAW2':'test','EDGE2':'test','RIVER':'clear','MEADOW':'clear','NX3':'development','RAW3':'development'}
sources=videos(p.parent/'S04')
def offset(k,j):
 if k not in ['W18','W12','H01','H03','H10']:return None
 r=sources[k]
 if 'offset' in r:return r['offset'][j]
 txt=(p.parent/'S03/research'/(r['event']+'.html')).read_text('utf8')
 return [int(x[1]) for x in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',txt)][j]
def tracking(k,log,base):
 out={}
 for name in ['S09','S10','no_warp','parent_head','three_hits','untrimmed']:
  n=hits=fine=confirmed=count=streak=best=linked=warp_seen=0
  last=set();first=firstgood=None;overlaps=[]
  for s,a in zip(log['samples'],base['samples'],strict=True):
   now=s['frame']/log['fps']
   truth=box(k,now)
   if not truth:last=set();streak=0;continue
   n+=1
   regions=[dict(box_xyxy=u.get('box',u.get('box_xyxy')),track_id=None,confirmed=False) for u in a['primary']+a['extras'] if u['label']=='smoke']
   if name!='S09':regions+=s[name]
   count+=len(regions)
   overlaps.append(max([iou(truth,r['box_xyxy']) for r in regions]+[0]))
   if overlaps[-1]>=.5:fine+=1
   valid=[r for r in regions if iou(truth,r['box_xyxy'])>=.3]
   if valid:
    if first is None:first=round(now,4)
    hits+=1
   checked=any(r['confirmed']for r in valid)
   if checked and firstgood is None:firstgood=round(now,4)
   confirmed+=int(checked)
   ids={r['track_id'] for r in valid if r['track_id'] is not None}
   if ids and last.intersection(ids):
    linked+=1
    if s['camera'] and s['camera']['shift']>=.02:warp_seen+=1
   last=ids
   streak=(streak+1 if valid else 0);best=max(best,streak)
  out[name]=dict(samples=n,localized=hits,iou50=fine,first_box=first,confirmed=confirmed,first_confirmed=firstgood,
                 mean_best_iou=round(sum(overlaps)/n,4),longest=best,links=linked,moving_links=warp_seen)
 return out
def build(k):
 d=read(p/'release'/(k+'.json'))
 assert d['sha256']==sha(Path(d['path'])) and set(names)==set(d['results'])
 category=new[k] if k in new else archive['clips'][k]['kind']
 if category=='extra_fire':category='training'
 item=dict(n=len(d['samples']),fps=d['fps'],sha256=d['sha256'],kind=category,versions={},ablation={},
           camera=sum(bool(r['camera']) for r in d['samples']),moving=sum(bool(r['camera'] and r['camera']['shift']>=.02) for r in d['samples']))
 for name,events in {**d['results'],**d['ablation']}.items():
  z=dict(count=len(events))
  if events:
   e=events[0];j=round(e['time_s']*d['fps'])
   z.update(time=e['time_s'],box=e['box_xyxy'],frame=j,offset=offset(k,j),score=e['score'],route=e.get('route','regular'))
  if k in ['NX2','NX3','RAW2','RAW3','EDGE2']:
   matched=[]
   for e in events:
    truth=box(k,e['time_s'])
    if truth and iou(e['box_xyxy'],truth)>=.3:matched.append(e['time_s'])
   z['matched']=matched[0] if matched else None
  if k not in new and name in archive['versions']:
   a=archive['clips'][k]['versions'][name]
   assert z['count']==a['count'] and z.get('time')==a.get('time') and z.get('offset')==a.get('offset')
  item['versions' if name in names else 'ablation'][name]=z
 if k in new and category!='clear':item['tracking']=tracking(k,d,read(Path(d['source_log'])))
 return item
def summary(clips):
 result={}
 for name in names:
  def subset(group):return [a['versions'][name] for a in clips.values() if a['kind']==group]
  def detected(group):return sum(v['count']>0 for v in subset(group))
  def total(group):return sum(v['count'] for v in subset(group))
  result[name]=dict(detected=detected('positive'),affected=detected('negative'),false_requests=total('negative'),
                    positive_requests=total('positive'),training=detected('training'),new=detected('test'),
                    test_requests=total('test'),matched=sum(a['matched'] is not None for a in subset('test')),
                    false_new=total('clear'),dev=detected('development'))
 return result
def merge():
 clips={k:build(k) for k in list(archive['clips'])+list(new)}
 table=summary(clips)
 for name,record in table.items():print(name,list(record.values()))
 for k in new:
  c=clips[k]
  print(k,[v.get('time')for v in c['versions'].values()],c['versions']['S10'],c.get('tracking',{}).get('S10'))
 output=dict(versions=names,summary=table,clips=clips,mist=MIST_SHA,context=CONTEXT_SHA)
 write(p/'results.json',output)
 with (p/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['clip','group','version','samples','requests','first_in_video_s','offset_in_archive_s','first_box_xyxy','first_matched_request_s','sha256'])
  for k,c in clips.items():
   for name in names:
    row=c['versions'][name]
    w.writerow([k,c['kind'],name,c['n'],row['count'],row.get('time'),row.get('offset'),row.get('box'),row.get('matched'),c['sha256']])
 with (p/'tracking.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['clip','variant','first_request_s','first_matched_request_s',*clips['NX2']['tracking']['S10']])
  for k,c in clips.items():
   for name,r in c.get('tracking',{}).items():
    v={**c['versions'],**c['ablation']}[name]
    w.writerow([k,name,v.get('time'),v.get('matched'),*r.values()])
 with (p/'sources.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['clip','group','dataset','author','license','reference','representation','frames','fps','sha256'])
  for k in list(new)+['IG1','IG4','AZ1','AZ2','AZ3']:
   t=read((p if k in new else old)/'media'/(k+'.json'))
   note=t.get('item',str(t.get('requested_byte_range',{})))+' '+str(t.get('first',t.get('start','')))+'-'+str(t.get('last',t.get('end','')))
   w.writerow([k,clips[k]['kind'],t.get('dataset',t.get('origin')),'Hopkins et al.' if k.startswith('AZ') else t.get('author','Wang et al.'),'Public Domain' if 'origin' in t else 'CC BY 4.0',t['source'],note,t['frames'],t['fps'],t['sha256']])
if __name__=='__main__':merge()
