from pathlib import Path
import csv,json,re
from collections import Counter
from zimam_v2.sadeem_s06 import verify,protect
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_materials import S06_SHA,NAMES
from zimam_v2.sadeem_four import videos

p=Path('.local/sadeem/S06')
q=p/'comparison'
prev=p.parent/'S05'
def table(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
rows=table(p/'data/manifest.csv')
def sources():
 credits=[]
 for f in sorted((p/'media').glob('*.json')):
  m=read(f)
  assert sha(Path(m['path']))==m['sha256']
  k=m['id']
  r=[a for a in rows if a['source_id']==k]
  credits.append([k,r[0]['split'] if r else ('extra' if k=='M6' else 'excluded'),len(r),m['title'],m['author'],' / '.join(m['license']),m['source'],m['sha256']])
 meta=read(p.parent/'S03/research/fireman.json')['metadata']
 authors=', '.join(x['name'] for x in meta['creators'])
 for d in sorted((p/'seq').iterdir()):
  k=d.name;r=[a for a in rows if a['source_id']==k]
  xml=p/'research'/(k+'.xml')
  if not xml.is_file():xml=p/'research'/(k.replace('train','fire')+'.xml')
  credits.append([k,r[0]['split'] if r else 'excluded',len(r),'FireMan-UAV-RGBT • Multiclass / '+k,authors,'CC BY 4.0','https://zenodo.org/records/13732947',sha(xml)])
 for v in ['S05','S04','S03']:
  for a in table(p.parent/v/'sources.csv'):
   m={k.lower():x for k,x in a.items()}
   k=m['id']
   r=[a for a in rows if a['source_id'] in [k,'uav-'+k]]
   if not r or any(b[0]==k for b in credits):continue
   credits.append([k,r[0]['split'],len(r),m.get('title',m.get('category')),m.get('author',m.get('credit')),m['license'],m['source'],m.get('sha256',m.get('sha256 or frame list'))])
 with (p/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f)
  w.writerow(['id','S06 split','samples incl crops','title','credit','license','source','sha256 or annotation sha256'])
  w.writerows(credits)
 print('Catalog',len(credits))
 return credits

def offsets(key,rec):
 if key not in ('H01','H03','H10','W12','W18'):return None
 if 'offset' in rec:return rec['offset']
 text=(p.parent/'S03/research'/(rec['event']+'.html')).read_text('utf8')
 return [int(t[1]) for t in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',text)]

def summary():
 protect(p,full=True)
 meta=read(p/'selected/provenance.json')
 assert verify(p/'data')==meta['manifest_sha256']
 assert S06_SHA==meta['candidate_sha256']==sha(p/'selected/weights/best.pt')
 old=read(prev/'comparison/five.json')
 weights={**old['models'],'S06':S06_SHA}
 images=read(q/'images.json')
 boxes=read(q/'materials.json')
 assert images['weights']==weights==boxes['weights']
 index={**videos(p.parent/'S04'),**read(prev/'fresh.json')}
 results={}
 for key,item in index.items():
  log=read(q/f'clip-{key}.json')
  assert log['weights']==weights and sha(Path(item['path']))==log['sha256']
  assert [s['frame'] for s in log['samples']]==list(range(0,log['frames'],log['stride']))
  offsets_s=offsets(key,item)
  entries={}
  for k in weights:
   requests=log['results'][k]
   r=dict(count=len(requests))
   if requests:
    e=requests[0];idx=round(e['time_s']*log['fps'])
    r.update(time=e['time_s'],frame=idx,box=e['box_xyxy'],score=e['score'],offset=offsets_s[idx] if offsets_s else None)
   entries[k]=r
  seen={label:sum(any(reg['label']==label for reg in s['regions']) for s in log['samples']) for label in NAMES}
  results[key]=dict(n=len(log['samples']),negative=old['results'][key]['negative'],data=entries,seen=seen)
  print(key,[r.get('offset') if offsets_s else r.get('time') for r in entries.values()],seen)
 pos=[v for v in results.values() if not v['negative']]
 neg=[v for v in results.values() if v['negative']]
 stats={k:dict(coverage=sum(bool(v['data'][k]['count']) for v in pos),
               false_clips=sum(bool(v['data'][k]['count']) for v in neg),
               wrong=sum(v['data'][k]['count'] for v in neg)) for k in weights}
 assert all(stats[k]==s for k,s in old['totals']['all']['stats'].items())
 assert sum(v['n'] for v in results.values())==3071 and len(pos)==10 and len(neg)==8
 print(stats)
 print('images',[(k,v['tp'],v['fp'],round(v['f1'],3)) for k,v in images['summary'].items()])
 clouds=read(q/'clouds.json')
 assert clouds['weights']==weights and len(clouds['samples'])==199
 write(q/'six.json',dict(models=weights,images=images['summary'],materials=boxes['classes'],groups=boxes['groups'],video=stats,clips=results,clouds={k:len(v) for k,v in clouds['requests'].items()}))
if __name__=='__main__':
 import sys
 sources()
 if 'sources' not in sys.argv:summary()
