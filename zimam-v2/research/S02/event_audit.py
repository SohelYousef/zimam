"""Locate the first request and check that the footage supports it."""
from pathlib import Path
import cv2,json
base=Path(__file__).resolve().parent
src=json.loads((base/"sources.json").read_text())
for m in ["original","s02"]:
    run=json.loads((base/"comparison"/(m+"-video.json")).read_text())
    for key in ["S7","S8","F2","C2"]:
        r=run[key]
        events=[e for e in r['events'] if e['event']=='review_requested']
        print(m,key,'decoded',r["frames"],r["sampled"],'flagged',r["flagged"],'requests',len(events))
        if not events:continue
        event=events[0]
        cap=cv2.VideoCapture(src[key]['path'])
        n=round(event["time_s"]*src[key]["fps"])
        cap.set(cv2.CAP_PROP_POS_FRAMES,n)
        ok,im=cap.read()
        assert ok
        cap.release()
        im=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        for e in events:
            if e['time_s']!=event['time_s']:break
            x,y,x2,y2=[int(a*b) for a,b in zip(e["box_xyxy"],[640,360,640,360])]
            cv2.rectangle(im,(x,y),(x2,y2),(30,220,245),2)
        print(event["time_s"],event["score"],event["box_xyxy"])
        cv2.imwrite(str(base/f"{m}-{key}.jpg"),im)
