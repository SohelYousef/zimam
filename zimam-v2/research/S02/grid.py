import json,cv2,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
for k,s in json.loads((here/'sources.json').read_text()).items():
    if k.startswith('C'):continue
    thumbs=[]
    for file in sorted((here/'frames'/k).glob('*.jpg')):
        w,h=(340,192) if s['width']>s['height'] else (180,320)
        a=cv2.resize(cv2.imread(str(file)),(w,h),interpolation=cv2.INTER_AREA)
        orig=a.copy()
        for v in range(10,100,10):
            for pos in range(0,100,2):
                for x,y in [(v,pos),(pos,v)]:
                    cv2.circle(a,(int(w*x/100),int(h*y/100)),1,(0,255,255) if v==50 else (240,180,20),-1)
        cv2.addWeighted(a,.65,orig,.35,0,a)
        strip=np.zeros((16,w,3),'uint8')
        cv2.putText(strip,file.stem,(4,13),0,.47,(220,255,255),1,cv2.LINE_AA)
        thumbs.append(np.vstack([a,strip]))
    ncol=3 if w>h else 6
    cv2.imwrite(str(here/(k+'_g.jpg')), np.vstack([np.hstack(thumbs[i:i+ncol]) for i in range(0,len(thumbs),ncol)]))
