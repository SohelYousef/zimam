from pathlib import Path
import json
p=Path(__file__).resolve().parent
def read(f):return json.loads((p/f).read_bytes())
data=read('results.json')
clips=data['clips']
def count(kind,n):
 return [c['metrics'][n] for c in clips.values() if c['kind']==kind]
data['groups']={}
for kind in ['negative','test','clear','fire','development','clear11']:
 data['groups'][kind]={}
 for n in ('S10','S11'):
  data['groups'][kind][n]={k:sum(r[k]for r in count(kind,n)) for k in ['boxes','localized','labeled','iou50','links','fast','opportunities','unmatched']}
data['runs']=[]
for ver,dev in [('S10','cpu'),('S11','cpu'),('S11','cuda')]:
 runs=[read('bench/'+ver+'-'+dev+'-'+str(i)+'.json') for i in [0,1]]
 row=dict(version=ver,device=dev,rate=sum(r['warm']for r in runs)/sum(r['seconds']for r in runs),times=[r['rate'] for r in runs],seconds=sum(r['total'] for r in runs)/2)
 data['runs'].append(row)
tpl=(p/'dashboard.tpl').read_text('utf8')
for key,obj in [('RESULTS_JSON',data),('VIEWS_JSON',read('views.json'))]:
 tpl=tpl.replace(key,json.dumps(obj,separators=(',',':'),allow_nan=False))
(p/'S11.html').write_text(tpl,'utf8')
print(data['groups']);print(data['runs'])
