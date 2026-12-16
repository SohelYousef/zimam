"""Export the actual frame of each archive request plus first requests in other clips."""
import cv2,json,re
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
q=p/'comparison'
def load(f):return json.loads(f.read_text('utf8'))
sources={}
for run in ['S02','S03','S04']:
 sources.update(load(p.parent/run/'sources.json'))
archives=['W18','H01','H03','H10','W12']
def offsets(key):
 if key not in archives:return []
 r=sources[key]
 if 'offset' in r:return r['offset']
 html=(p.parent/'S03/research'/(r['event']+'.html')).read_text('utf8')
 return [int(t[1]) for t in re.findall(r'>(\d+)_([-+]\d+)\.jpg<',html)]
def build():
 cv2.setNumThreads(2)
 out=p/'proof'
 out.mkdir(exist_ok=True)
 records=[]
 grids=[]
 for key in archives+['B07','G03','A01','A02','S7','G02','S8','F2','C2']:
  src=q/('clip-'+key+'.json')
  if not src.is_file():continue
  log=load(src)
  off=offsets(key)
  if key in archives:assert len(off)==log['frames'] and off.count(0)==1
  byframe={}
  for mode,rep in log['results'].items():
   for i,event in enumerate(rep['requests']):
    if i and key not in archives+['B07','G03','A01','A02']:continue
    idx=round(event['time_s']*log['fps'])
    byframe.setdefault(idx,{}).setdefault(tuple(event['box_xyxy']),[]).append(mode)
  if not byframe:continue
  cap=cv2.VideoCapture(sources[key]['path'])
  cur=-1
  for idx,boxes in sorted(byframe.items()):
   while cur<idx:
    assert cap.grab()
    cur+=1
   ok,im=cap.retrieve()
   assert ok
   h,w=im.shape[:2]
   for j,(coords,modes) in enumerate(boxes.items()):
    name=f'{key}-{idx}-{j}.jpg'
    label=key+' #'+str(idx)+' '+','.join(modes)
    dt=off[idx] if off else None
    if dt!=None: label+=f' {dt:+}s'
    print(label,[round(x,3) for x in coords],flush=True)
    records.append(dict(key=key,frame=idx,offset=dt,box=coords,modes=modes,file=name))
    ww=1120; hh=round(h*ww/w)
    img=cv2.resize(im,(ww,hh),interpolation=cv2.INTER_AREA)
    a,b,c,d=coords
    cv2.rectangle(img,(round(ww*a),round(hh*b)),(round(ww*c),round(hh*d)),(15,177,255),3)
    assert cv2.imwrite(str(out/name),img,[cv2.IMWRITE_JPEG_QUALITY,91])
    if key in archives or 'detail' in modes or 'motion' in modes:
     grid=np.zeros((248,410,3),np.uint8)
     ratio=min(410/ww,220/hh)
     x,y=round(ww*ratio),round(hh*ratio)
     grid[28:28+y,:x]=cv2.resize(img,(x,y),interpolation=cv2.INTER_AREA)
     cv2.putText(grid,label,(5,20),0,.425,(245,245,245),1,cv2.LINE_AA)
     grids.append(grid)
  cap.release()
 (out/'index.json').write_text(json.dumps(records,indent=2),'utf8')
 while len(grids)%3:grids.append(np.zeros_like(grids[0]))
 if grids:assert cv2.imwrite(str(p/'proof.jpg'),np.vstack([np.hstack(grids[i:i+3]) for i in range(0,len(grids),3)]))
if __name__=='__main__':build()
