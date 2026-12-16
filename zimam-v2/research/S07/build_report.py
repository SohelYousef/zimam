from pathlib import Path
import json,cv2,base64,csv
from zimam_v2.sadeem_compare import read
p=Path('.local/sadeem/S07')
q=p/'comparison'
cv2.setNumThreads(2)
def jpeg(f):
 im=cv2.imread(str(f));assert im is not None,f
 h,w=im.shape[:2]
 if w>850:im=cv2.resize(im,(850,round(850*h/w)),interpolation=3)
 return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',im,[1,83])[1]).decode()
d=read(q/'seven.json');m=read(q/'materials.json');dense=read(q/'dense.json')
audit=read(q/'audited.json')
assert audit['weights']==d['weights']
d['audit']=audit['stats']
d['density']=dense['metrics'];d['late_smoke']=dense['late_smoke']
for group in ['previous','mixed','training','late','similar']:
 d[group]=m[group] if group not in ('late','similar') else audit[group]
 for r in d[group]:
  r['url']=jpeg(r.pop('file'))
  if group not in ('late','similar'):r['outputs']['dense']=dense['predictions'][r['name']]
old=read(q/'images.json')['rows']
d['legacy']=[]
for i,r in enumerate(old['S07']):
 assert all((v[i]['group'],v[i]['file'])==(r['group'],r['file']) for v in old.values())
 file=p.parent/'S04/comparison'/r['group']/'test/images'/r['file']
 d['legacy'].append(dict(name=file.stem,refs=[dict(label='Fire-Smoke',box=b) for b in r['reference']],url=jpeg(file),
    outputs={k:[dict({'label':'Fire-Smoke'},**a) for a in v[i]['predictions']] for k,v in old.items()}))
az=[json.loads(l) for l in (p/'azores-dense.jsonl').read_text().splitlines()]
assert az[-1]['event']=='replay_finished' and az[-1]['sampled']==199 and az[-1]['review_requests']==1
d['azdense']={k:sum(any(z['label']==k for z in a['regions']) for a in az if a['event']=='region_proposals') for k in ['smoke','fog','cloud','steam']}
d['credits']=list(csv.reader((p/'sources.csv').open(encoding='utf-8-sig')))[1:]
for row in d['credits']:
 if row[0] in ('val01','train20','train22','train23'):row[1]='late'
 if row[0]=='val05':row[1]='exposed'
 if row[0]=='train21':row[1]='similar'
footer=(p.parent/'S03/template.html').read_text('utf8').split('<footer>')[1].split('</footer>')[0]
doc=(p/'template.html').read_text('utf8').replace('@@CREDITS@@',footer).replace('@@JS@@',(p/'report.js').read_text('utf8'))
doc=doc.replace('@@PAYLOAD@@',json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c'))
(p/'S07.html').write_text(doc,'utf8')
print('Report',len(doc))
