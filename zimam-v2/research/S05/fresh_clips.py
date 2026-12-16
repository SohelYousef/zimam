from pathlib import Path
import subprocess,cv2
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S05')
q=p/'test_clips'
q.mkdir(exist_ok=True)
selected={'F3':(20,'fog'),'D3':(17,'dust'),'T1':(7,'mixed'),'S3':(120,'smoke')}
idx={}
for key,(start,label) in selected.items():
 rec=read(p/'media'/(key+'.json'))
 assert sha(Path(rec['path']))==rec['sha256']
 assert rec['sha256'] not in [x['sha256'] for x in read(p/'training_sources.json').values()]
 dest=q/(key+'.mp4')
 subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-n','-ss',str(start),'-i',rec['path'],
                 '-t','36','-map','0:v:0','-an','-c:v','libx264','-preset','veryfast','-threads','3',
                 '-crf','15','-pix_fmt','yuv420p','-r',str(rec['fps']),str(dest)],check=True)
 cap=cv2.VideoCapture(str(dest))
 n=round(cap.get(7));fps=cap.get(5)
 assert abs(n/fps-36)<.12 and cap.read()[0]
 cap.release()
 idx[key]=dict(path=dest.as_posix(),sha256=sha(dest),original=rec['sha256'],begin=start,
               frames=n,fps=fps,kind=label)
 print(key,n,fps,flush=True)
write(p/'fresh.json',idx)
