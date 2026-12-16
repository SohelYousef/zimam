"""Pair five versions, validate recordings, save first-request evidence and source catalog."""
from pathlib import Path
import cv2, re, json,csv
import numpy as np
from collections import Counter
from zimam_v2.sadeem_s05 import PREVIOUS,protect,TRAIN
from zimam_v2.sadeem_scene import LABELS,SCENE_SHA,S05_SHA
from zimam_v2.sadeem_compare import sha,read,summarize
from zimam_v2.sadeem_four import videos
p=Path('.local/sadeem/S05')
q=p/'comparison'
prior=p.parent/'S04'
models={**PREVIOUS,'S05':S05_SHA}
archive=['W18','H01','H03','H10','W12']
negative=['F3','D3','T1','G03','B07','A01','A02','C2']
cv2.setNumThreads(2)
def offsets(key,rec):
 if key not in archive:return None
 if 'offset' in rec:return rec['offset']
 doc=(p.parent/'S03/research'/(rec['event']+'.html')).read_text('utf8')
 return [int(t[1]) for t in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',doc)]
def make():
 protect(p)
 assert sha(p/'scene/classes.pt')==SCENE_SHA and sha(p/'finetune/weights/best.pt')==S05_SHA
 images=read(q/'images.json')
 assert models==images['weights']
 scenes=read(q/'scenes.json')
 assert SCENE_SHA==scenes['classes']
 index={**videos(prior),**read(p/'fresh.json')}
 assert len(index)==18 and len(set(r['sha256'] for r in index.values()))==18
 results={}
 thumbs=[]
 (p/'proof').mkdir(exist_ok=True)
 for key,item in index.items():
  rec=read(q/f'clip-{key}.json')
  assert rec['weights']==models and rec['classes']==SCENE_SHA and rec['sha256']==sha(Path(item['path']))
  samples=rec['samples']
  assert [s['frame'] for s in samples]==list(range(0,rec['frames'],rec['stride']))
  assert set(rec['results'])==set(models)
  offsets_s=offsets(key,item)
  if offsets_s:assert len(offsets_s)==rec['frames']
  data={}
  for k in models:
   val=rec['results'][k]
   r=dict(count=len(val))
   if val:
    event=val[0]
    idx=round(event['time_s']*rec['fps'])
    r.update(time=event['time_s'],frame=idx,score=event['score'],box=event['box_xyxy'],
             offset=offsets_s[idx] if offsets_s else None)
   data[k]=r
  scenes_counts=Counter(s['scene'] for s in samples)
  results[key]=dict(data=data,n=len(samples),negative=key in negative,old=rec['historical'],
                    counts=scenes_counts,uncertain=sum(s['uncertain'] for s in samples),source_sha=rec['sha256'])
  if key in archive:print(key,[data[k].get('offset') for k in models])
  r=data['S05']
  if not r['count']:continue
  idx=r['frame']
  fr=next(s for s in samples if s['frame']==idx)
  r['scene']=fr['scene']
  r['uncertain']=fr['uncertain']
  cap=cv2.VideoCapture(item['path'])
  for n in range(idx+1):assert cap.grab()
  ok,img=cap.retrieve()
  cap.release()
  assert ok
  h,w=img.shape[:2]
  w,h=880,round(h*880/w)
  img=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
  a,b,c,d=r['box']
  cv2.rectangle(img,(round(w*a),round(h*b)),(round(w*c),round(h*d)),(16,180,255),3)
  assert cv2.imwrite(str(p/'proof'/(key+'.jpg')),img)
  tile=np.zeros((230,336,3),np.uint8)
  tile[27:]=cv2.resize(img,(336,203),interpolation=cv2.INTER_AREA)
  cv2.putText(tile,key+' / '+fr['scene']+(' ?' if fr['uncertain'] else '')+' / '+str(r['time'])+'s',(6,19),0,.52,(225,247,251),1,cv2.LINE_AA)
  thumbs.append(tile)
 while len(thumbs)%3:thumbs.append(np.zeros_like(thumbs[0]))
 cv2.imwrite(str(p/'proof.jpg'),np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0,len(thumbs),3)]))
 totals={}
 for title,subset in [('all',results),('fresh',[k for k,v in results.items() if not v['old']]),('prior',[k for k,v in results.items() if v['old']])]:
  pos=[results[k] for k in subset if k not in negative]
  neg=[results[k] for k in subset if k in negative]
  totals[title]=dict(n=len(subset),positive=len(pos),negative=len(neg),samples=sum(results[k]['n'] for k in subset),
    stats={k:dict(coverage=sum(bool(x['data'][k]['count']) for x in pos),
                  false_clips=sum(bool(x['data'][k]['count']) for x in neg),
                  wrong=sum(x['data'][k]['count'] for x in neg)) for k in models})
  print(title,totals[title])
 credits=[]
 for src in sorted((p/'media').glob('*.json')):
  m=read(src)
  assert sha(Path(m['path']))==m['sha256']
  k=m['id']
  use='train' if k in TRAIN else 'test' if k in read(p/'fresh.json') else 'excluded'
  kind=(TRAIN[k][0] if k in TRAIN else read(p/'fresh.json')[k]['kind'] if use=='test' else
        {'F2':'ground montage','S2':'infrared','D4':'unclear dust'}[k])
  credits.append(dict(id=k,split=use,kind=kind,source=m['source'],author=m['author'],license=' / '.join(m['license']),title=m['title'],sha256=m['sha256'],path=m['path']))
 with (p/'sources.csv').open('w',newline='',encoding='utf-8-sig') as f:
  out=csv.DictWriter(f,fieldnames=credits[0].keys());out.writeheader();out.writerows(credits)
 scene_stats={}
 for name,rows in [('four',[r for r in scenes['rows'] if r['ref'] in LABELS[:4]]),('all',[r for r in scenes['rows'] if r['ref']!='mixed']),('aerial',[r for r in scenes['rows'] if r['key'] in ('F3','D3','S3','G02')])]:
  scene_stats[name]=dict(total=len(rows),correct=sum(r['scene']==r['ref'] for r in rows),
                          uncertain=sum(r['uncertain'] for r in rows),confident_correct=sum(r['scene']==r['ref'] and not r['uncertain'] for r in rows))
 print(scene_stats)
 report=dict(models=models,scene=SCENE_SHA,summary=images['summary'],totals=totals,results=results,
             classes=scenes['summary'],scene_stats=scene_stats,credits=credits)
 (q/'five.json').write_text(json.dumps(report,allow_nan=False,indent=2),'utf8')
if __name__=='__main__':make()
