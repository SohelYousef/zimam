"""Summaries and timestamps, no duplicated sites in the historical cohort."""
from compare import p,old,names,keys,new,prior
from pathlib import Path
import csv,json,re
from zimam_v2.sadeem_compare import read,sha,write
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_s09 import CENTER_SHA,MASK_SHA
from zimam_v2.sadeem_s08 import FUSION_SHA
from zimam_v2.sadeem_patches import DINO_SHA
sources=videos(p.parent/'S04')
def offset(k,j):
 if k not in ['W18','W12','H01','H03','H10']:return None
 r=sources[k]
 if 'offset' in r:return r['offset'][j]
 txt=(p.parent/'S03/research'/(r['event']+'.html')).read_text('utf8')
 return [int(x[1]) for x in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',txt)][j]
clips={}
for k in keys+new:
 d=read(p/'final'/(k+'.json'))
 assert d['sha256']==sha(Path(d['path']))
 item=dict(n=len(d['samples']),fps=d['fps'],sha256=d['sha256'],kind=prior['clips'][k]['category'] if k in keys else 'extra_fire',versions={})
 for name,events in d['results'].items():
  z=dict(count=len(events))
  if events:
   e=events[0];j=round(e['time_s']*d['fps'])
   z.update(time=e['time_s'],box=e['box_xyxy'],frame=j,offset=offset(k,j),score=e['score'])
  if k in keys and name!='S09':
   earlier=prior['clips'][k]['data'][name]
   assert earlier['count']==len(events) and earlier.get('time')==z.get('time')
  item['versions'][name]=z
 for c in ['steam','smoke']:
  item[c+'_boxes']=sum(sum(t['label']==c for t in s['extras']+s['primary']) for s in d['samples'])
 item['conflicts']=sum(len(s['conflicts']) for s in d['samples'])
 clips[k]=item
hist=[k for k in keys if clips[k]['kind'] in ['positive','negative']]
assert len(hist)==18 and sum(clips[k]['n'] for k in hist)==3071
table={}
box=read(p/'final-boxes.json')['summary']
for name in names:
 def n(k):return clips[k]['versions'][name]['count']
 pos=[k for k in hist if clips[k]['kind']=='positive']
 neg=[k for k in hist if k not in pos]
 row=dict(detected=sum(n(k)>0 for k in pos),affected=sum(n(k)>0 for k in neg),false_requests=sum(n(k) for k in neg),new=sum(n(k)>0 for k in new),new_requests=sum(n(k) for k in new),low=box['low'][name]['localized'],steam=box['steam'][name]['tp'],wa=n('WA8'))
 table[name]=row
 print(name,list(row.values()))
output=dict(versions=names,summary=table,clips=clips,static=box,heads=[CENTER_SHA,MASK_SHA],backbone=DINO_SHA,fusion=FUSION_SHA,detectors={**prior['detectors'],'S09':prior['detectors']['S08']})
if __name__=='__main__':
 write(p/'results.json',output)
 with (p/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['clip','group','version','samples','requests','first_in_video_s','offset_in_archive_s','first_box_xyxy','sha256'])
  for k,c in clips.items():
   for name in names:
    row=c['versions'][name]
    w.writerow([k,c['kind'],name,c['n'],row['count'],row.get('time'),row.get('offset'),row.get('box'),c['sha256']])
 with (p/'sources.csv').open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.writer(fp);w.writerow(['clip','dataset','author','license','reference','download','representation','frames','fps','sha256','frame_payload_sha256'])
  for k in new:
   t=read(p/'media'/(k+'.json'))
   w.writerow([k,t['dataset'],'Hopkins et al.' if k.startswith('AZ') else 'Wang et al.','CC BY 4.0',t['source'],t.get('mirror',t['source']),t.get('item','0001 raw MP4 packets 8684-8983')+' '+str(t.get('first',''))+'-'+str(t.get('last','')),t['frames'],t['fps'],t['sha256'],t['rgb_input_hash']])
 for n in ['W12','H01','IG4']:print(n,clips[n]['versions']['S09'])
