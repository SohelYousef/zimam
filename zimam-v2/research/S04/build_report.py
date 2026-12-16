"""Assemble a self-contained, offline Arabic comparison from measured artifacts."""
from evidence import p,q,load,offsets,archives
from zimam_v2.sadeem_compare import summarize,sha
from zimam_v2.sadeem_four import checkpoints
from zimam_v2.video import S04_SHA
import cv2,json,csv,base64
def compact(f):
 im=cv2.imread(str(f))
 assert im is not None
 h,w=im.shape[:2]
 factor=min(1.,1024/max(h,w))
 if factor<1:im=cv2.resize(im,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
 ok,data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,86])
 assert ok
 return 'data:image/jpeg;base64,'+base64.b64encode(data).decode()
cv2.setNumThreads(2)
video=load(q/'video-complete.json')
weights=video['weights']
assert weights==load(q/'images-complete.json')['weights']
assert weights=={k:sha(f) for k,f in checkpoints(p.relative_to(p.parents[2]),S04_SHA).items()}
models=list(weights)
subsets=['new','web','prior']
summaries={}
frames=[]
merged={k:[] for k in models}
for group in subsets:
 pool={k:load(q/f'{k}-{group}.json') for k in models}
 assert all(v['sha256']==weights[k] for k,v in pool.items())
 summaries[group]={k:v['summary'] for k,v in pool.items()}
 for k in models:merged[k].extend(pool[k]['rows'])
 for idx,row in enumerate(pool['S04']['rows']):
  vals={k:v['rows'][idx] for k,v in pool.items()}
  assert all(r['file']==row['file'] and r['reference']==row['reference'] for r in vals.values())
  frames.append(dict(file=row['file'],group=group,ref=row['reference'],
                     src=compact(q/group/'test/images'/row['file']),
                     boxes={k:v['predictions'] for k,v in vals.items()}))
summaries['all']={k:summarize(vals) for k,vals in merged.items()}
assert len(frames)==114
modes=models+['directional','motion','detail','filtered']
ctx=load(q/'context-eval.json')
direction=load(q/'directional-confirmed.json')
proof=load(p/'proof/index.json')
proofs={}
clips={}
negative=['G03','B07','A01','A02','C2']
for key,n in video['counts'].items():
 file=q/f'clip-{key}.json'
 log=load(file)
 assert ctx['videos'][key]['source_log']==direction[key]['source_log']==sha(file)
 assert weights==log['weights'] and n==len(log['samples'])
 ts=offsets(key)
 info=dict(fps=log['fps'],negative=key in negative,sampled=n,frames=log['frames'],data={})
 for m,rep in dict(**log['results'],directional=direction[key],filtered=ctx['videos'][key]).items():
  rows=rep['requests']
  d=dict(count=len(rows))
  if rows:
   first=rows[0]
   idx=round(first['time_s']*log['fps'])
   d.update(sec=first['time_s'],offset=ts[idx] if ts else None,frame=idx,score=first['score'])
   if ts: assert d['offset']>=0
   item=next((z for z in proof if z['key']==key and z['frame']==idx and z['box']==first['box_xyxy']),None)
   if item:
    d['pic']=item['file']
    if item['file'] not in proofs:proofs[item['file']]=compact(p/'proof'/item['file'])
   if m in models+['directional']:assert item,key
  info['data'][m]=d
 clips[key]=info
assert len(clips)==14 and sum(video['counts'].values())==2629
totals={m:dict(positive=sum(int(bool(r['data'][m]['count'])) for r in clips.values() if not r['negative']),
               wrong=sum(int(bool(r['data'][m]['count'])) for r in clips.values() if r['negative']),
               false_requests=sum(r['data'][m]['count'] for r in clips.values() if r['negative'])) for m in modes}
print(totals,flush=True)
for key in archives:print(key,[clips[key]['data'][m].get('offset') for m in modes])
for group in ['all','new','web','prior']:
 for k,v in summaries[group].items():
  print(group,k,v['tp'],v['fp'],round(v['precision']*100,2),round(v['recall']*100,2),round(v['f1']*100,2))
with (p/'sources.csv').open(encoding='utf-8-sig') as f:
 credits=[dict(id=r['ID'],group=r['Group'],kind=r['Category'],href=r['Source'],title=r['Event'],rights=r['License']) for r in csv.DictReader(f) if r['Group']!='excluded']
assert {r['id'] for r in credits}==set(load(p/'sources.json'))
record=dict(weights=weights,images=summaries,totals=totals,clips=clips,archives=archives,
            context_images=ctx['summary'],full_match={k:r['same'] for k,r in direction.items()})
(q/'four.json').write_text(json.dumps(record,indent=2,allow_nan=False),'utf8')
data=json.dumps(dict(**record,proofs=proofs,frames=frames,credits=credits),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
doc=(p/'template.html').read_text('utf8')
footer=(p.parent/'S03/template.html').read_text('utf8').split('<footer>')[1].split('</footer>')[0]
doc=doc.replace('@@FOOTER@@',footer).replace('@@DATA@@',data)
(p/'S04.html').write_text(doc,encoding='utf8')
print(len(doc),'bytes',len(proofs),'photos',record['full_match'])
