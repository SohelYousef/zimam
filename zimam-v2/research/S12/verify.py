"""Audit local sources, manifests, prior versions, model hashes and real single-frame replay results."""
import csv,hashlib
from assess import *
from acquire import records
from zimam_v2.sadeem_s12 import LightHead
def check(f,h):
 if sha(Path(f))!=h:raise RuntimeError('Hash mismatch: '+str(f))
def audit():
 d=read(p/'final.json')
 cfg=read(p/'locked.json')
 check('zimam_v2/sadeem_s12.py',cfg['impl'])
 assert cfg['light']==LIGHT_SHA==d['light']
 LightHead(p/'selected')
 meta=read(p/'fit.json')
 assert meta['sha256']==LIGHT_SHA and meta['parent']==sha(p/'selected/quality.npz')
 for f,h in zip(['S09/learn/data.json','S10/train/labels.json'],meta['replay'],strict=True):check(p.parent/f,h)
 train={s['origin']for s in meta['samples']}
 evaluation={s['name']for r in fresh.values()if r['group']!='learn12'for s in r['samples']}
 assert train.isdisjoint(evaluation) and len(train)==71 and len(evaluation)==52
 assert {n.split('_')[0] for n in train}=={'karkkila','ruokolahti'} and {n.split('_')[0]for n in evaluation}=={'heinola'}
 for k,r in fresh.items():
  for s in r['samples']:
   f=p/'frames'/s['name']
   check(f,s['sha256']);check(f.with_suffix('.txt'),s['label_sha'])
   assert records[f.name]['checksum']==s['source'] and records[f.with_suffix('.txt').name]['checksum']=='sha256:'+s['label_sha']
   assert (s['name'] in train)==(r['group']=='learn12')
 assert len(d['clips'])==50 and len(d['versions'])==12 and d['total']==4689
 n=0
 for k,it in d['clips'].items():
  log=read(p/'release'/(k+'.json'));a=compute(k)
  assert canonical(log)==canonical(a) and it['metrics']==summary(k,a)['metrics']
  check(log['path'],it['sha256']);n+=len(log['samples'])
  prev=read(Path(log['origin']))
  for v in names:
   req=log['results'][v]
   assert len(req)==it['versions'][v]['count']
   assert (req[0]['time_s'] if req else None)==it['versions'][v]['time']
   if v!='S12':assert req==prev['results'][v]
  for s in log['samples']:assert s['S12'][:len(s['S11'])]==s['S11']
 assert n==d['total']
 with (p/'all-versions.csv').open(encoding='utf-8-sig',newline='')as f:
  csvrows=list(csv.DictReader(f));assert len(csvrows)==600
  for r in csvrows:assert int(r['requests'])==d['clips'][r['key']]['versions'][r['version']]['count']
 runs=sampled=0
 for f in (p/'checks').glob('*.jsonl'):
  m=read(f.with_suffix('.json'));check(f,m['sha256'])
  rows=[json.loads(line)for line in f.read_text('utf8').splitlines()]
  log=read(p/'release'/(f.stem+'.json'))
  assert rows[0]['light_sha256']==LIGHT_SHA and rows[-1]['event']=='replay_finished'
  times=[e['time_s']for e in rows if e['event']=='review_requested']
  assert times==[e['time_s'] for e in log['results']['S12']],f.name
  tr=[e for e in rows if e['event']=='smoke_tracks']
  for a,b in zip(tr,log['samples'],strict=True):
   assert a['frame']==b['frame']
   assert [(t['track_id'],t['confirmed']) for t in a['regions']]==[(t['track_id'],t['confirmed'])for t in b['S12']],f.name
  runs+=1;sampled+=len(tr)
 assert runs>=11
 print('Training & held-out data, all 600 results and',runs,'replays checked',sampled,flush=True)
 prior=read(p/'previous.json');backups=read(p/'backup-hashes.json')
 for f,h in backups.items():check(f,h)
 for f,h in prior.items():check(f,h)
 with Path('../ZIMAM-review/inventory.csv').open(encoding='utf-8-sig')as f:inventory=list(csv.DictReader(f))
 for s in inventory:check(Path('..')/s['relative_path'],s['sha256'].lower())
 result=dict(previous=len(prior),backups=len(backups),original=len(inventory),reviews=runs,live_samples=sampled,samples=n,versions=12,clips=50,model=LIGHT_SHA)
 print(result,flush=True)
 if not (p/'verified.json').exists():write(p/'verified.json',result)
if __name__=='__main__':audit()
