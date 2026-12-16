from pathlib import Path
import cv2, numpy as np, xml.etree.ElementTree as ET
p=Path(__file__).resolve().parent
def items(d):
 f=p/'research'/(d.name+'.xml')
 if not f.exists():f=p/'research'/(d.name.replace('train','fire')+'.xml')
 tags={x.get('name'):x for x in ET.parse(f).getroot().findall('image')}
 for file in sorted(d.glob('*.jpg')):
  x=tags[file.stem]
  boxes=[]
  for b in x.findall('box'):
   label=b.get('label')
   if label not in ['fire_region','smoke_region']:continue
   xy=[max(0,min(1,float(b.get(k))/int(x.get(side)))) for k,side in zip(('xtl','ytl','xbr','ybr'),('width','height','width','height'))]
   if xy[2]>xy[0] and xy[3]>xy[1]:boxes.append([0 if label=='smoke_region' else 4,*xy])
  intensity=x.findtext('.//attribute[@name="smoke_intensity"]')
  yield file,intensity,boxes
if __name__=='__main__':
 rows=[]
 for d in sorted((p/'seq').glob('*')):
  r=list(items(d))
  if not r:continue
  low=[a for a in r if a[1]=='low']
  print(d.name,len(r),len(low))
  tiles=[]
  for j in np.linspace(0,len(low or r)-1,4).astype(int):
   f,level,boxes=(low or r)[j]
   tile=cv2.resize(cv2.imread(str(f)),(250,145),interpolation=cv2.INTER_AREA)
   for cls,x,y,b,h in boxes:
    cv2.rectangle(tile,(int(x*250),int(y*145)),(int(b*250),int(h*145)),(0,210,255) if not cls else (0,0,255))
   cv2.putText(tile,d.name+' '+f.stem[-4:]+' '+str(level),(5,15),0,.41,(0,0,0),3)
   cv2.putText(tile,d.name+' '+f.stem[-4:]+' '+str(level),(5,15),0,.41,(245,255,245),1)
   tiles.append(tile)
  rows.append(np.hstack(tiles))
 cv2.imwrite(str(p/'sequences.jpg'),np.vstack(rows))
