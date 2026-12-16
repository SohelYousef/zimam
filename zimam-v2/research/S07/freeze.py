from pathlib import Path
import shutil
from zimam_v2.sadeem_s06 import verify_finished, PREVIOUS,S05_SHA,SCENE_SHA,S06_SHA
from zimam_v2.sadeem_regions import REGION_SHA
from zimam_v2.sadeem_compare import read,write,sha
p=Path('.local/sadeem/S07')
prev=p.parent/'S06'
print(verify_finished(prev),flush=True)
snap=read(prev/'previous.json')
for f in prev.rglob('*'):
 if f.is_file():snap[f.as_posix()]=sha(f)
write(p/'previous.json',snap)
(p/'backups').mkdir()
for k,h in {**PREVIOUS,'S05':S05_SHA,'S05-scene':SCENE_SHA,'S06':S06_SHA,'S06-regions':REGION_SHA}.items():
 f=prev/({'S06':'selected/weights/best.pt','S06-regions':'regions/boxes.pt'}.get(k,'backups/'+k+'.pt'))
 dest=p/'backups'/(k+'.pt')
 shutil.copyfile(f,dest)
 assert sha(f)==sha(dest)==h
print(len(snap),'previous files and eight backups')
