"""Exercise the normal offline CLI on the CPU with the final bundle."""
from pathlib import Path
import torch,cv2,json,time,sys
from zimam_v2.__main__ import main
p=Path('.local/sadeem/S10')
torch.set_num_threads(4);cv2.setNumThreads(2)
q=p/'cpu';q.mkdir(exist_ok=True)
for k in (sys.argv[1:] or ['IG4','RAW2','RAW3','EDGE2','NX3','NX2','MEADOW']):
 f=q/(k+'.jsonl')
 if f.is_file():continue
 src=p/'release'/(k+'.json')
 start=time.perf_counter()
 rc=main(['video','--module','sadeem','--s10','--source-id',k,'--weights',str(p/'selected/detector.pt'),'--video',json.loads(src.read_bytes())['path'],'--output',str(f)])
 assert not rc
 rows=[json.loads(line) for line in f.read_text('utf8').splitlines()]
 print(k,rows[-1]['sampled'],round(time.perf_counter()-start,2),[r['time_s'] for r in rows if r['event']=='review_requested'],flush=True)
