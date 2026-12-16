"""Transcode local silent excerpts for all versions, with explicit source times."""
from pathlib import Path
import subprocess,sys,cv2
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S10')
def excerpt(k,key,start,end,category):
 src=read(p/'media'/(k+'.json'))
 assert sha(Path(src['path']))==src['sha256']
 path=p/'media'/(key+'.mp4')
 args=['ffmpeg','-v','error','-n','-threads','3','-ss',str(start),'-i',src['path'],'-frames:v',str(30*(end-start)),'-vf','setpts=PTS-STARTPTS,fps=30,scale=960:540','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','16',str(path)]
 subprocess.run(args,check=True)
 cap=cv2.VideoCapture(str(path))
 assert cap.get(5)==30 and cap.get(7)==30*(end-start) and cap.read()[0]
 cap.release()
 write(path.with_suffix('.json'),dict(id=key,origin=k,author=src['author'],source=src['source'],parent=src['sha256'],start=start,end=end,path=path.as_posix(),fps=30.,frames=30*(end-start),sha256=sha(path),category=category))
if __name__=='__main__':
 k,key,start,end,category=sys.argv[1:]
 excerpt(k,key,int(start),int(end),category)
