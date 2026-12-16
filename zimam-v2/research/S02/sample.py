"""Inspect evenly spaced extracted frames during annotation. Run from zimam-v2."""
import cv2, json
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

here=Path(__file__).resolve().parent
ids=json.loads((here/"sources.json").read_text())
def sample(item):
    key,s=item
    d=here/"frames"/key
    d.mkdir(parents=True,exist_ok=True)
    stream=cv2.VideoCapture(s["path"])
    positions=[int((i+.5)*s['frames']/12) for i in range(12)]
    thumbs=[]
    for i,f in enumerate(positions):
        stream.set(cv2.CAP_PROP_POS_FRAMES,f)
        ret,im=stream.read()
        assert ret and abs(stream.get(cv2.CAP_PROP_POS_FRAMES)-1-f)<.1
        h,w=im.shape[:2]
        file=d/f"{key}_{i:02d}.jpg"
        if not file.exists(): assert cv2.imwrite(str(file),im,[cv2.IMWRITE_JPEG_QUALITY,96])
        t=cv2.resize(im,(256,144) if w>h else (135,240),interpolation=cv2.INTER_AREA)
        strip=np.zeros((18,t.shape[1],3),dtype='uint8')
        cv2.putText(strip,f"{key}_{i:02d}  {f/s['fps']:.1f}s",(4,13),0,.42,(255,255,255),1,cv2.LINE_AA)
        thumbs.append(np.vstack((t,strip)))
    stream.release()
    cols=4 if w>h else 6
    sheet=np.vstack([np.hstack(thumbs[j:j+cols]) for j in range(0,len(thumbs),cols)])
    cv2.imwrite(str(here/(key+".jpg")),sheet)
    print(key,flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(sample,ids.items()))
