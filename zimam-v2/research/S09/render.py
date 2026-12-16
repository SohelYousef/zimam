from pathlib import Path
import json,base64,cv2,numpy as np
from zimam_v2.sadeem_compare import read
from zimam_v2.core import iou
p=Path('.local/sadeem/S09')
a=read(p/'results.json');clips=a['clips']
data=read(p/'final-boxes.json')
pics=p/'preview';pics.mkdir(exist_ok=True)
cv2.setNumThreads(2)
def pic(dest,im=None):
 f=pics/(dest+'.jpg')
 if im is not None:
  h,w=im.shape[:2];width=min(830,w)
  cv2.imwrite(str(f),cv2.resize(im,(width,round(width*h/w)),interpolation=3),[1,87])
 return 'data:image/jpeg;base64,'+base64.b64encode(f.read_bytes()).decode()
details={}
for k,item in clips.items():
 d=read(p/'final'/(k+'.json'))
 sample={s['frame']:s for s in d['samples']}
 frames=set(v['frame'] for v in item['versions'].values() if v['count'])
 item['fallback']=item['versions']['S09'].get('frame',item['versions']['S08'].get('frame',list(sample)[len(sample)//2]))
 frames.add(item['fallback'])
 want={'IG4':[0,9,10,11,12,14,18,21,22,23,24],'IG1':[0,10,20,70,130,210,290],'AZ1':[0,10,60,120,200],'AZ2':[0,40,100,170,200],'AZ3':[0,60,110,210,230],'H01':[40,46,49,50,54,62,68],'W12':[40,48,56,60,62,63,64,70,75],'WA8':[r['frame'] for r in data['wa']],'G03':[40,140,230,320,420,510],'S7':[0,100,400,800,1000]}.get(k,[])
 frames.update(want)
 item['pics']={}
 missing={j for j in frames if not (pics/f'{k}-{j}.jpg').exists()}
 if missing:
  cap=cv2.VideoCapture(d['path'])
  for j in sorted(missing):
   cap.set(1,j);ok,im=cap.read()
   assert ok and abs(cap.get(1)-j-1)<1.2,(k,j)
   pic(f'{k}-{j}',im)
  cap.release()
 for n in frames:item['pics'][n]=pic(f'{k}-{n}')
 if want:
  details[k]=[]
  for n in want:
   s=sample[n]
   main=[dict(label=r['label'],score=r['score'],box=r['box_xyxy'],kind='main') for r in s['primary']]
   extra=[dict(**r,kind='added') for r in s['extras']]
   conflict=[dict(**r,kind='conflict') for r in s['conflicts']]
   ref=[] if k!='WA8' else [dict(**r,kind='truth') for t in data['wa'] if t['frame']==n for r in t['refs']]
   details[k].append(dict(frame=n,items=main+extra+conflict+ref))
examples=[]
for r in data['rows']:
 if not (r['light'] or r['source']=='G03'):continue
 name=r['name'];path=Path(r['file'])
 kind='smoke' if r['light'] else 'steam'
 preds=[t for t in r['outputs']['S09'] if t['label']==kind]
 refs=[dict(**t,kind='truth') for t in r['refs'] if t['label']==kind]
 top=max([iou(t['box'],v['box']) for t in preds for v in refs] or [0.])
 examples.append(dict(name=name,src=pic(name,cv2.imread(str(path))),items=refs+[dict(**t,kind='added') for t in preds],best=top))
a['details']=details;a['examples']=sorted(examples,key=lambda t:-t['best'])
foot=(p.parent/'S08/template.html').read_text('utf8').split('<footer>')[1].split('</footer>')[0]
hp=(p.parent/'S03/template.html').read_text('utf8').split('<footer>')[1].split('</footer>')[0].replace('USGS videos, public domain.','USGS Mount St. Helens video includes copyrighted material.').replace('Full credits in sources.csv.','')
html=(p/'template.html').read_text('utf8').replace('%%FOOT%%',foot.replace('%%FOOT%%',hp)).replace('%%DATA%%',json.dumps(a,separators=(',',':')))
(p/'S09.html').write_text(html,'utf8')
print(len(html),len(clips),len(examples),len(list(pics.glob('*.jpg'))))
