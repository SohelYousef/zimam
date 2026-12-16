"""Paired CLI timings, same decoded frames, no subsampling changes, warm frames exclude startup."""
from pathlib import Path
import cv2,torch,sys,json,time,statistics as stats
from zimam_v2.core import ReviewEngine
from zimam_v2.video import replay
from zimam_v2.sadeem_compare import read,write
torch.set_num_threads(4)
cv2.setNumThreads(2)
p=Path('.local/sadeem/S11');old=p.parent/'S10'
out=p/'bench';out.mkdir(exist_ok=True)
def run(key,version,device,tag):
 f=out/(tag+'-events.jsonl')
 if (out/(tag+'.json')).exists():return
 src=old/'release'/(key+'.json')
 if not src.is_file():src=p/'s10logs'/(key+'.json')
 d=read(src)
 times=[];events=[]
 engine=ReviewEngine('sadeem',key)
 def receive(e):
  if e['event']=='smoke_tracks':
   if device=='cuda':torch.cuda.synchronize()
   times.append(time.perf_counter())
  events.append(e)
 started=time.perf_counter()
 replay(engine,Path(d['path']),p/'selected/detector.pt',None,receive,**({'s10':True} if version=='S10' else {'s11':True,'device':device}))
 elapsed=time.perf_counter()-started
 assert events[-1]['event']=='replay_finished' and len(times)==len(d['samples'])
 assert [r['frame']for r in events if r['event']=='smoke_tracks']==[s['frame'] for s in d['samples']]
 delta=[b-a for a,b in zip(times[2:],times[3:])]
 summary=dict(key=key,version=version,device=device,total=elapsed,n=len(times),warm=len(delta),seconds=sum(delta),rate=len(delta)/sum(delta),median_ms=round(1000*stats.median(delta),3),p95_ms=round(1000*sorted(delta)[int(.95*(len(delta)-1))],3),requests=[r['time_s']for r in events if r['event']=='review_requested'])
 content=''.join(json.dumps(row,allow_nan=False)+'\n' for row in events)
 with f.open('x',encoding='utf8') as fp:fp.write(content)
 write(out/(tag+'.json'),summary)
 print(tag,summary,flush=True)
if __name__=='__main__':
 print(torch.cuda.get_device_name(0),flush=True)
 if len(sys.argv)>1:
  for k in sys.argv[1:]:run(k,'S11','cuda',k)
 else:
  sequence=[('S10','cpu'),('S11','cpu'),('S11','cuda')]
  for i,items in enumerate([sequence,list(reversed(sequence))]):
   for ver,dev in items:run('RAW2',ver,dev,ver+'-'+dev+'-'+str(i))
