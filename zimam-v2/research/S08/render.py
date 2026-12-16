"""Standalone Arabic evidence viewer with exact sampled frames."""
from totals import *
import base64,cv2,numpy as np
cv2.setNumThreads(2)
gallery=p/'report-img'
gallery.mkdir(exist_ok=True)
def picture(k,n,path):
 dest=gallery/f'{k}-{n}.jpg'
 if not dest.is_file():
  if str(path).endswith('.jpg'):im=cv2.imread(str(path))
  else:
   cap=cv2.VideoCapture(str(path));cap.set(1,n);ok,im=cap.read();assert ok,(path,n)
   assert abs(cap.get(1)-n-1)<1.1,(k,n)
   cap.release()
  h,w=im.shape[:2]
  cv2.imwrite(str(dest),cv2.resize(im,(768,round(h*768/w)),interpolation=3),[1,85])
 return 'data:image/jpeg;base64,'+base64.b64encode(dest.read_bytes()).decode()
def run():
 for k in keys:
  item=clips[k]
  for name,v in item['data'].items():
   if v['count']:
    picture(k,v['frame'],d[k]['path'])
  mid=read(p/'evidence'/(k+'.json'))['samples'][item['n']//2]['frame']
  item['fallback']=item['data']['S07'].get('frame',mid)
  picture(k,item['fallback'],d[k]['path'])
  item['pictures']={f.stem.split('-')[-1]:picture(k,int(f.stem.split('-')[-1]),d[k]['path']) for f in gallery.glob(k+'-*.jpg')}
 examples=[]
 for k in ['WA8','G03','test05','test03']:
  rr=read(q/('roi-'+k+'.json'))
  if k.startswith('test'):rr=[rr[j] for j in np.linspace(0,len(rr)-1,5).astype(int)]
  for r in rr:
   n=r['frame']
   path=d[k]['path'] if k in d else p.parent/'S06/seq'/k/f'frame_{n:06d}.jpg'
   examples.append(dict(**r,picture=picture(k,n,path)))
 footer=(p.parent/'S03/template.html').read_text('utf-8').partition('<footer>')[2].partition('</footer>')[0].replace('USGS videos, public domain.','Mount St. Helens UAS imagery by Angie Diefenbach. Video by Liz Westby. Some content is copyrighted.').replace('Full credits in sources.csv.','')
 data=dict(names=names,results=table,clips=clips,rois=examples,static=read(p/'comparison/final.json')['static_images'])
 html=(p/'template.html').read_text('utf-8').replace('%%DATA%%',json.dumps(data,separators=(',',':'))).replace('%%FOOT%%',footer)
 (p/'S08.html').write_text(html,'utf-8')
 print(len(html),len(examples),len(list(gallery.glob('*'))))
if __name__=='__main__':run()
