"""Build local S03 side-by-side comparison. No remote assets."""
import json,csv,base64
from pathlib import Path
from zimam_v2.sadeem_compare import read
import cv2
p=Path(__file__).resolve().parent
q=p/'comparison'
paired=read(q/'paired.json')
models=list(paired['weights'])
assert models==['v1','S02','S03']
training=list(csv.DictReader((p/'finetune/results.csv').open()))
best=max(training,key=lambda a:float(a['metrics/mAP50-95(B)']))
data=dict(paired=paired,epochs=len(training),best=int(best['epoch']),metrics={},videos={},frames=[],models=models)
for split in ['prior','web']:
 results=[read(q/(k+'-'+split+'.json')) for k in models]
 data['metrics'][split]=[r['summary'] for r in results]
 if split=='prior':data['metrics']['retention']=[r['legacy_summary'] for r in results]
 for rows in zip(*(r['rows'] for r in results),strict=True):
  a=rows[0]
  assert all((r['file'],r['reference'])==(a['file'],a['reference']) for r in rows)
  im=cv2.imread(str(q/split/'test/images'/a['file']))
  h,w=im.shape[:2]
  if w>920:im=cv2.resize(im,(920,round(h*920/w)),interpolation=cv2.INTER_AREA)
  d=base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,87])[1]).decode()
  data['frames'].append(dict(src='data:image/jpeg;base64,'+d,name=a['file'],split=split,ref=a['reference'],
                        pred=[r['predictions'] for r in rows],hits=[r['tp'] for r in rows]))
for k in models:
 r=read(q/(k+'-video.json'))
 for name in paired['frames']:
  result=r[name]
  data['videos'].setdefault(name,[]).append({key:result[key] for key in ['sampled','request_times','flagged']})
data['sources']={k:{a:v[a] for a in ['event','source','license','split']} for k,v in read(p/'sources.json').items()}
html=(p/'template.html').read_text('utf8').replace('__RESULTS__',json.dumps(data,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
html=html.replace('__EVIDENCE__',base64.b64encode((p/'requests.jpg').read_bytes()).decode())
(p/'S03.html').write_text(html,'utf8')
print(len(training),best['epoch'],len(data['frames']),len(html))
