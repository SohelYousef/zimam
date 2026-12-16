"""Join the official sparse samples without interpolation. Synthetic 1 Hz review clock."""
from acquire import *
from zimam_v2.sadeem_compare import read,write,sha
import subprocess
specs={'FIR12':('k1',range(61,74),'learn12'),'FAR12':('k8',range(60,70),'learn12'),
       'MOVE12':('k8',range(115,127),'learn12'),'CUT12':('k3',range(20,33),'learn12'),
       'CROWN12':('r80',range(110,121),'learn12'),'PINE12':('r85',range(110,122),'learn12'),
       'PALE12':('h25',range(15,30),'blind12'),'SIDE12':('h28',range(153,168),'blind12'),
       'CLEAN12':('h24',[12,13,15,16,17,19,20,21,23,24],'clear12')}
specs['ENTRY12']=('h28',range(13,25),'entry12')
md=p/'media';md.mkdir(exist_ok=True)
def labels(f):
 boxes=[]
 for line in f.read_text().splitlines():
  cls,x,y,w,h=map(float,line.split())
  assert cls==0
  boxes.append([max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)])
 return boxes
def make(key):
 k,js,group=specs[key]
 file=md/(key+'.json')
 if file.is_file():return True
 paths=[out/x for x in ids({k:js},['jpg'])]
 if not all(f.is_file() for f in paths):return False
 movie=md/(key+'.mp4')
 items=[]
 proc=subprocess.Popen(['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','1','-i','-','-c:v','libx264','-preset','veryfast','-threads','3','-crf','15','-pix_fmt','yuv420p',str(movie)],stdin=subprocess.PIPE)
 for f,j in zip(paths,js):
  t=f.with_suffix('.txt')
  assert 'sha256:'+sha(t)==records[t.name]['checksum']
  items.append(dict(name=f.name,index=j,source=records[f.name]['checksum'],label_sha=sha(t),sha256=sha(f),boxes=labels(t)))
  proc.stdin.write(cv2.imread(str(f)).tobytes())
 proc.stdin.close();assert proc.wait()==0
 path=movie.relative_to(Path.cwd()).as_posix()
 assert cv2.VideoCapture(path).get(7)==len(js)
 write(file,dict(key=key,group=group,path=path,sha256=sha(movie),source=fname(k),fps=1,frames=len(js),samples=items))
 print(key,len(js),sum(len(s['boxes'])for s in items),flush=True)
 return True
if __name__=='__main__':
 for key in specs:
  if not make(key):print(key,'pending',flush=True)
