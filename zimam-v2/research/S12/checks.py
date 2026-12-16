from assess import *
import cv2,torch,time
from zimam_v2.video import replay
torch.set_num_threads(3);cv2.setNumThreads(2)
out=p/'checks';out.mkdir(exist_ok=True)
for k in sys.argv[1:]:
 f=out/(k+'.jsonl')
 if f.is_file():continue
 log=compute(k)
 engine=ReviewEngine('sadeem',k)
 events=[];start=time.perf_counter()
 replay(engine,Path(log['path']),p/'selected/detector.pt',None,events.append,s12=True,device='cuda')
 elapsed=time.perf_counter()-start
 tr=[e for e in events if e['event']=='smoke_tracks']
 assert [a['frame']for a in tr]==[s['frame']for s in log['samples']]
 assert events[-1]['event']=='replay_finished'
 requests=[e['time_s']for e in events if e['event']=='review_requested']
 counted=[e['time_s']for e in log['results']['S12']]
 diffs=[a['frame']for a,b in zip(tr,log['samples']) if [(x['track_id'],x['confirmed']) for x in a['regions']]!=[(x['track_id'],x['confirmed'])for x in b['S12']]]
 print(k,round(elapsed,2),requests,counted,diffs[:8],flush=True)
 with f.open('x',encoding='utf8') as fp:
  for row in events:fp.write(json.dumps(row,allow_nan=False)+'\n')
 write(out/(k+'.json'),dict(total_s=elapsed,n=len(tr),requests=requests,expected=counted,track_change_frames=diffs,sha256=sha(f)))
