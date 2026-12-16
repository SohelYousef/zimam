from pathlib import Path
from zimam_v2.sadeem_compare import summarize,read,sha
import base64,cv2,json
p=Path('.local/sadeem/S05')
q=p/'comparison'
def jpeg(f,size=850):
 im=cv2.imread(str(f))
 h,w=im.shape[:2]
 if max(w,h)>size:
  factor=size/max(w,h)
  im=cv2.resize(im,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
 ok,data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])
 assert ok
 return 'data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii')
cv2.setNumThreads(2)
a=read(q/'five.json')
sc=read(q/'scenes.json')
imgs=read(q/'images.json')['rows']
extra={}
for k,x in a['results'].items():
 if x['data']['S05']['count']:
  extra[k]=jpeg(p/'proof'/(k+'.jpg'))
frames=[]
for j,r in enumerate(imgs['S05']):
 f=p.parent/'S04/comparison'/r['group']/'test/images'/r['file']
 frames.append(dict(name=r['file'],group=r['group'],ref=r['reference'],src=jpeg(f),
                    boxes={k:v[j]['predictions'] for k,v in imgs.items()}))
for r in sc['rows']:
 f=Path(r.pop('path'))
 assert sha(f)==r.pop('sha256')
 r.update(src=jpeg(f),file=f.name)
a['scenes']=sc['rows']
a['gallery']=frames
a['proof']=extra
a['subsets']={g:{k:summarize([r for r in lst if r['group']==g]) for k,lst in imgs.items()} for g in ['new','web','prior']}
a['subsets']['all']=a['summary']
doc=(p/'template.html').read_text('utf8')
footer=(p.parent/'S04/template.html').read_text('utf8')
footer=(p.parent/'S03/template.html').read_text('utf8').split('<footer>')[1].split('</footer>')[0]
footer=footer.replace('Full credits in sources.csv.', 'Earlier credits in S03/sources.csv and S04/sources.csv. See the S05 source table above for each additional recording.')
doc=doc.replace('@@CREDITS@@',footer).replace('@@PAYLOAD@@',json.dumps(a,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c'))
(p/'S05.html').write_text(doc,'utf8')
print(len(doc),len(a['scenes']),len(extra),len(frames))
