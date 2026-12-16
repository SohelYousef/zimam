from pathlib import Path
import csv,json,sys,re
from collections import Counter
from zimam_v2.sadeem_s07 import S07_SHA,NAMES,protect,verify
from zimam_v2.sadeem_compare import read,write,sha
from zimam_v2.sadeem_four import videos
from zimam_v2.sadeem_patches import PATCH_SHA,DINO_SHA
p=Path('.local/sadeem/S07')
q=p/'comparison';prev=p.parent/'S06'
def tab(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def sources():
 rows=tab(p/'data/manifest.csv')
 authors=', '.join(r['name'] for r in read(p.parent/'S03/research/fireman.json')['metadata']['creators'])
 credits=[]
 s=read(p/'media/U1.json')
 credits.append(['U1','train',23,'USGS','Public Domain',s['title'],s['source'],s['sha256']])
 for d in sorted((p/'seq').iterdir()):
  k=d.name
  f=prev/'research'/(k+'.xml')
  if not f.exists():f=prev/'research'/(k.replace('train','fire')+'.xml')
  g=[r for r in rows if r['source_id']==k and r['origin']=='FireMan']
  role='exposed' if k=='val05' else 'similar' if k=='train21' else 'late' if k in ('val01','train20','train22','train23') else g[0]['split'] if g else 'excluded'
  credits.append([k,role,len(list(d.glob('*.jpg'))) if role in ('similar','late') else len(g),authors,'CC BY 4.0','FireMan-UAV-RGBT · '+k,'https://zenodo.org/records/13732947',sha(f)])
 for a in tab(prev/'sources.csv'):
  if a['id']=='M6' or (any(r['source_id'] in (a['id'],'uav-'+a['id']) for r in rows if r['origin']=='S06') or a['S06 split']=='test') and not any(t[0]==a['id'] for t in credits):
   credits.append([a['id'],'S06','','%s'%a['credit'],a['license'],a['title'],a['source'],a['sha256 or annotation sha256']])
 with (p/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['id','split','new samples','credit','license','title','source','source or annotation sha256']);w.writerows(credits)
 print('catalog',len(credits),Counter((r['origin'],r['split']) for r in rows))
def offsets(key,item):
 if key not in ('H01','H03','H10','W12','W18'):return None
 if 'offset' in item:return item['offset']
 text=(p.parent/'S03/research'/(item['event']+'.html')).read_text('utf-8')
 return [int(t[1]) for t in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',text)]
def combine():
 meta=read(p/'finetune/provenance.json')
 assert sha(p/'finetune/weights/best.pt')==meta['candidate_sha256']==S07_SHA
 assert verify(p/'data')==meta['manifest_sha256']
 assert sha(p/'regions/boxes.pt')==PATCH_SHA and sha(p/'regions/dino/model.safetensors')==DINO_SHA
 material=read(q/'materials.json')
 prior=read(prev/'comparison/six.json')
 images=read(q/'images.json')
 weights={**prior['models'],'S07':S07_SHA}
 assert material['weights']==weights==images['weights']
 info={**videos(p.parent/'S04'),**read(p.parent/'S05/fresh.json')}
 clips={}
 for k,s in info.items():
  d=read(q/f'clip-{k}.json')
  assert d['sha256']==s['sha256']==sha(Path(s['path'])) and weights==d['weights']
  assert [r['frame'] for r in d['samples']]==list(range(0,d['frames'],d['stride']))
  r=prior['clips'][k]
  assert r['n']==len(d['samples'])
  requests=d['results']['S07']
  x=dict(count=len(requests))
  if requests:
   e=requests[0];idx=round(e['time_s']*d['fps']);o=offsets(k,s)
   x.update(time=e['time_s'],box=e['box_xyxy'],frame=idx,score=e['score'],offset=o[idx] if o else None)
  r['data']['S07']=x
  r['seen07']={c:sum(any(b['label']==c for b in z['regions']) for z in d['samples']) for c in NAMES}
  clips[k]=r
  print(k,[(e.get('offset') if offsets(k,s) else e.get('time')) for e in [r['data'][j] for j in ['S06','S07']]])
 assert sum(r['n'] for r in clips.values())==3071
 pos=[r for r in clips.values() if not r['negative']]
 neg=[r for r in clips.values() if r['negative']]
 stats={k:dict(coverage=sum(bool(r['data'][k]['count']) for r in pos),false_clips=sum(bool(r['data'][k]['count']) for r in neg),wrong=sum(r['data'][k]['count'] for r in neg)) for k in weights}
 assert all(stats[k]==s for k,s in prior['video'].items())
 print('Videos',stats)
 clouds=read(q/'clip-M6.json')
 assert clouds['weights']==weights and len(clouds['samples'])==199
 counts={}
 for key,folder in [('S06',prev),('S07',p)]:
  cli=[json.loads(l) for l in (folder/'azores.jsonl').read_text().splitlines()]
  assert cli[-1]['event']=='replay_finished' and cli[-1]['sampled']==199 and cli[0]['sha256']==weights[key]
  record={}
  for t in ['material_boxes','region_proposals']:
   samples=[a for a in cli if a['event']==t]
   assert [a['frame'] for a in samples]==[a['frame'] for a in clouds['samples']]
   record[t]={c:sum(any(z['label']==c for z in a['regions']) for a in samples) for c in NAMES}
  record['requests']=cli[-1]['review_requests']
  counts[key]=record
 print('Azores',counts)
 write(q/'seven.json',dict(weights=weights,video=stats,clips=clips,images=images['summary'],azores=counts,extra_requests={k:len(v) for k,v in clouds['results'].items()},results=material['results'],combined=material['combined']))
if __name__=='__main__':
 sources()
 if 'sources' not in sys.argv:combine()
